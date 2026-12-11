"""Independent recurrent DQN with bounded history replay and separate targets."""
import json
from pathlib import Path
import numpy as np
from tf_compat import tf
from experiments.core import Streams
from experiments.protocol import scientific_config
from agents.recurrent import window_lstm
from agents.utils import fc

class Replay:
    schema = 2

    def __init__(self, capacity, dimensions):
        self.capacity=int(capacity); self.size=0; self.cursor=0
        self.arrays=[]
        for width in dimensions:
            self.arrays.append(dict(obs=np.empty((capacity,width),np.float32),
                next_obs=np.empty((capacity,width),np.float32), action=np.empty(capacity,np.int32),
                reward=np.empty(capacity,np.float32), terminal=np.empty(capacity,np.bool_),
                episode_boundary=np.empty(capacity,np.bool_)))

    def add(self, obs, actions, rewards, next_obs, terminal, episode_boundary=None):
        if episode_boundary is None:
            episode_boundary = terminal
        if terminal and not episode_boundary:
            raise ValueError('A terminal state must end its episode')
        k=self.cursor
        for i,a in enumerate(self.arrays):
            for name,value in [('obs',obs[i]),('next_obs',next_obs[i]),('action',actions[i]),
                               ('reward',rewards[i]),('terminal',terminal),
                               ('episode_boundary',episode_boundary)]: a[name][k]=value
        self.size=min(self.size+1,self.capacity); self.cursor=(k+1)%self.capacity

    def sequences(self, agent, indices, length):
        """Left-pad histories, stopping at an episode boundary or the oldest retained item.

        Sample endpoints uniformly; only the endpoint contributes a TD loss.
        The preceding observations reconstruct memory under current parameters.
        """
        data = self.arrays[agent]
        indices = np.asarray(indices, dtype=np.int64)
        obs = np.zeros((len(indices), length, data['obs'].shape[1]), np.float32)
        mask = np.zeros((len(indices), length), np.float32)
        oldest = self.cursor if self.size == self.capacity else 0
        for row, endpoint in enumerate(indices):
            k = int(endpoint)
            for column in range(length - 1, -1, -1):
                obs[row, column] = data['obs'][k]
                mask[row, column] = 1.
                if k == oldest:
                    break
                previous = (k - 1) % self.capacity
                if data['episode_boundary'][previous]:
                    break
                k = previous
        next_obs = np.concatenate([obs[:, 1:], data['next_obs'][indices, None]], axis=1)
        next_mask = np.concatenate([mask[:, 1:], np.ones((len(indices), 1), np.float32)], axis=1)
        return dict(obs=obs, mask=mask, next_obs=next_obs, next_mask=next_mask,
                    **{key: data[key][indices] for key in ('action', 'reward', 'terminal')})

    @property
    def nbytes(self): return sum(a.nbytes for agent in self.arrays for a in agent.values())

    def save(self, directory):
        directory=Path(directory);directory.mkdir()
        (directory/'index.json').write_text(json.dumps(dict(schema=self.schema,size=self.size,cursor=self.cursor,capacity=self.capacity)))
        for i,a in enumerate(self.arrays):
            for start in range(0,self.size,4096):
                np.savez_compressed(str(directory/('%d_%d.npz'%(i,start))),
                                    **{k:v[start:min(start+4096,self.size)] for k,v in a.items()})

    def load(self, directory):
        directory=Path(directory);index=json.loads((directory/'index.json').read_text())
        schema = index.get('schema', 1)
        if schema not in (1, self.schema):
            raise ValueError('Unknown replay schema')
        if index['capacity']!=self.capacity or not 0<=index['size']<=self.capacity or not 0<=index['cursor']<self.capacity:
            raise ValueError('Replay identity mismatch')
        for i,a in enumerate(self.arrays):
            for start in range(0,index['size'],4096):
                with np.load(str(directory/('%d_%d.npz'%(i,start))),allow_pickle=False) as data:
                    chunk = slice(start, min(start + 4096, index['size']))
                    for key, values in a.items():
                        if schema == 1 and key == 'episode_boundary':
                            # The original SUMO runner used its time limit as the only done signal.
                            values[chunk] = data['terminal']
                        elif schema == 1 and key == 'terminal':
                            values[chunk] = False
                        else:
                            values[chunk] = data[key]
        self.size=index['size'];self.cursor=index['cursor']

class DQLController:
    def __init__(self, env, family, seed, training=True):
        from agents.controller import initialization_stream
        if any(env.n_w_ls):
            raise ValueError('Standalone controllers require wave-only observations')
        self.family=family; self.training=training;self.config=env.config['MODEL_CONFIG'];c=self.config
        self.rng=Streams(seed);self.learning_steps=0;self.scheduler_steps=0
        self.exploration_start = 0
        self.exploration_mode = 'baseline'
        self.continuation_epsilon = None
        if 'continuation_epsilon_init' in c:
            self.continuation_epsilon = {
                'epsilon_init': c['continuation_epsilon_init'],
                'epsilon_min': c['epsilon_min'],
                'epsilon_decay': 'linear',
                'epsilon_decay_steps': c['continuation_epsilon_decay_steps'],
            }
        self.backward_calls=0;self.minibatch_updates=0;self.batch_histogram={};self.diagnostics=[]
        self.previous_done=True
        self.batch=c.getint('batch_size');self.gamma=c.getfloat('gamma')
        self.sequence_length=c.getint('sequence_length')
        self.history=[[] for _ in env.n_s_ls]
        self.reward_norm=c.getfloat('reward_norm');self.reward_clip=c.getfloat('reward_clip')
        self.signature=dict(observation='wave_v1',kind='controller',network=env.network,family=family,n_s=list(map(int,env.n_s_ls)),
            n_a=list(map(int,env.n_a_ls)),config=scientific_config(env.config),assets=env.asset_hashes,
            lanes=env.metric.lanes,reward='learner_boundary_scaled_v3',architecture='dqn_window_lstm_v2',n_w=list(map(int,env.n_w_ls)))
        self.replay=Replay(c.getint('buffer_size'),env.n_s_ls) if training else None
        self.graph=tf.Graph();self.policies=[];self.online=[];self.target=[];self.updates=[]
        with self.graph.as_default(), initialization_stream(self.rng['initialization']):
            tf.set_random_seed(seed)
            for i,(width,actions) in enumerate(zip(env.n_s_ls,env.n_a_ls)):
                with tf.variable_scope('agent%d'%i):
                    obs=tf.placeholder(tf.float32,[None,self.sequence_length,int(width)],name='obs')
                    mask=tf.placeholder(tf.float32,[None,self.sequence_length],name='mask')
                    def net(x, valid, scope, reuse=False):
                        with tf.variable_scope(scope, reuse=reuse):
                            flat=tf.reshape(x,[-1,int(width)])
                            h=fc(flat, 'fcw', c.getint('num_fw'))
                            architecture = c.get('q_architecture', 'fc_lstm')
                            if architecture in ('fc_fc', 'fc_fc_lstm'):
                                h = fc(h, 'fc2', c.getint('num_fw2', fallback=c.getint('num_fw')))
                            encoded=tf.reshape(h,[-1,self.sequence_length,int(h.shape[1])])
                            h = (encoded[:, -1] if architecture == 'fc_fc' else
                                 window_lstm(encoded,valid,c.getint('num_lstm'),'lstm'))
                            return tf.layers.dense(h,int(actions),name='q')
                    q=net(obs,mask,'online')
                    online=tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES,scope='agent%d/online'%i)
                    self.online.extend(online)
                    entry=dict(obs=obs,mask=mask,q=q)
                    if training:
                        nxt=tf.placeholder(tf.float32,[None,self.sequence_length,int(width)],name='next_obs')
                        next_mask=tf.placeholder(tf.float32,[None,self.sequence_length],name='next_mask')
                        tq=net(nxt,next_mask,'target')
                        target=tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES,scope='agent%d/target'%i)
                        self.target.extend(target)
                        action=tf.placeholder(tf.int32,[None]);reward=tf.placeholder(tf.float32,[None])
                        terminal=tf.placeholder(tf.bool,[None]);lr=tf.placeholder(tf.float32,[])
                        selected=tf.reduce_sum(q*tf.one_hot(action,int(actions)),axis=1)
                        if c.getboolean('double_q', fallback=False):
                            online_next = net(nxt, next_mask, 'online', reuse=True)
                            greedy = tf.argmax(online_next, axis=1, output_type=tf.int32)
                            bootstrap = tf.gather_nd(tq, tf.stack([tf.range(tf.shape(tq)[0]), greedy], axis=1))
                        else:
                            bootstrap = tf.reduce_max(tq, axis=1)
                        y=tf.stop_gradient(reward+self.gamma*(1.-tf.cast(terminal,tf.float32))*bootstrap)
                        loss=tf.losses.huber_loss(y,selected)
                        grads=tf.gradients(loss,online);norm=tf.global_norm(grads)
                        clipped,_=tf.clip_by_global_norm(grads,c.getfloat('max_grad_norm'))
                        optimizer=tf.train.AdamOptimizer(lr,epsilon=c.getfloat('adam_epsilon'))
                        metrics=dict(td_loss=loss,td_abs=tf.reduce_mean(tf.abs(selected-y)),predicted_q=tf.reduce_mean(selected),target_q=tf.reduce_mean(y),grad_norm=norm)
                        with tf.control_dependencies(list(metrics.values())):
                            update=optimizer.apply_gradients(zip(clipped,online))
                        entry.update(next_obs=nxt,next_mask=next_mask,action=action,reward=reward,terminal=terminal,lr=lr,
                                     update=update,metrics=metrics,target=y)
                self.policies.append(entry)
            self.sync=[tf.assign(t,o) for o,t in zip(self.online,self.target)]
            self.variables=tf.global_variables();self.trainable=tf.trainable_variables()
            self.saver=tf.train.Saver(self.variables,max_to_keep=0)
            self.inference_saver=tf.train.Saver(self.online,max_to_keep=0)
            from experiments.runtime import session_config
            self.sess=tf.Session(config=session_config(self.config))
            self.sess.run(tf.global_variables_initializer())
            if training:self.sess.run(self.sync)

    @property
    def lr(self):
        from agents.controller import scheduled
        return scheduled(self.config,'lr',self.scheduler_steps)

    @property
    def epsilon(self):
        from agents.controller import scheduled
        schedule = self.continuation_epsilon if self.exploration_mode == 'continuation' else self.config
        return scheduled(schedule,'epsilon',self.epsilon_steps)

    @property
    def epsilon_steps(self):
        return self.scheduler_steps - self.exploration_start

    def reset(self):
        self.previous_done=True
        self.history=[[] for _ in self.policies]
    def flush(self,*args,**kwargs): pass
    def transform_rewards(self,rewards):
        scaled=np.asarray(rewards,dtype=np.float32)/self.reward_norm
        learner=np.clip(scaled,-self.reward_clip,self.reward_clip) if self.reward_clip>0 else scaled
        return learner,learner!=scaled

    def act(self,obs,env,learning):
        if learning and not self.training:raise ValueError('Inference-only controller')
        if self.previous_done:
            self.history=[[] for _ in self.policies]
        feed={}
        for i,(p,o) in enumerate(zip(self.policies,obs)):
            self.history[i].append(np.asarray(o,dtype=np.float32).copy())
            self.history[i]=self.history[i][-self.sequence_length:]
            count=len(self.history[i])
            window=np.zeros((1,self.sequence_length,len(o)),np.float32)
            mask=np.zeros((1,self.sequence_length),np.float32)
            window[0,-count:]=self.history[i];mask[0,-count:]=1.
            feed.update({p['obs']:window,p['mask']:mask})
        q=self.sess.run([p['q'] for p in self.policies],feed)
        actions=[]
        for values in q:
            actions.append(int(self.rng['policy'].randint(values.shape[1])) if learning and self.rng['policy'].rand()<self.epsilon else int(np.argmax(values[0])))
        return actions,[],[]

    def observe(self,obs,decision,rewards,next_obs,done,learning,*,terminal=False):
        """SUMO's done is a time limit; a true absorbing state can be marked explicitly."""
        reward,clipped=self.transform_rewards(rewards)
        if learning:
            if not self.training:raise ValueError('Inference-only controller')
            self.replay.add(obs,decision[0],reward,next_obs,terminal,episode_boundary=done)
            self.learning_steps+=1;self.scheduler_steps+=1
            if self.learning_steps>=self.config.getint('learning_starts') and self.replay.size>=self.batch and self.learning_steps%self.config.getint('update_interval')==0:
                batches = self.config.getint('updates_per_trigger')
                for _ in range(batches):
                    for i,p in enumerate(self.policies):
                        index=self.rng['replay'].choice(self.replay.size,self.batch,replace=False)
                        data=self.replay.sequences(i,index,self.sequence_length)
                        feed={p[k]:v for k,v in data.items()};feed[p['lr']]=self.lr
                        metrics,_=self.sess.run([p['metrics'],p['update']],feed)
                        age = (self.replay.cursor - 1 - index) % self.replay.capacity
                        metrics.update(replay_age_mean=float(np.mean(age)), replay_size=self.replay.size,
                                       learning_rate=self.lr, epsilon=self.epsilon, agent=i,
                                       learning_steps=self.learning_steps)
                        for phase in range(int(p['q'].shape[-1])):
                            metrics['phase_%d_samples' % phase] = int(np.sum(data['action'] == phase))
                        self.diagnostics.append(metrics)
                self.backward_calls+=1;self.minibatch_updates+=batches
                self.batch_histogram[self.batch]=self.batch_histogram.get(self.batch,0)+batches
            if self.learning_steps%self.config.getint('target_interval')==0:self.sess.run(self.sync)
        self.previous_done=bool(done)
        return reward,clipped

    def state(self):
        return dict(rng=self.rng.state(),history=[[o.copy() for o in h] for h in self.history],**{k:getattr(self,k) for k in ('learning_steps','scheduler_steps','exploration_start','exploration_mode',
            'backward_calls','minibatch_updates','batch_histogram','previous_done')})
    def restore_state(self,state):
        import copy
        state=copy.deepcopy(state)
        # Older full checkpoints used the learner's original exploration clock.
        self.exploration_start = state.pop('exploration_start', 0)
        self.exploration_mode = state.pop('exploration_mode', 'baseline')
        if self.exploration_mode not in ('baseline', 'continuation'):
            raise ValueError('Unknown checkpoint exploration mode')
        if self.exploration_mode == 'continuation' and self.continuation_epsilon is None:
            raise ValueError('Checkpoint requires a continuation exploration schedule')
        if not 0 <= self.exploration_start <= state['scheduler_steps']:
            raise ValueError('Invalid exploration origin in checkpoint')
        self.rng.restore(state['rng'])
        for k,v in state.items():
            if k!='rng':setattr(self,k,v)
    def assert_finite(self):
        for value in self.sess.run(self.variables):
            if not np.isfinite(value).all():raise FloatingPointError('Nonfinite DQL parameters')
    def close(self):self.sess.close()
