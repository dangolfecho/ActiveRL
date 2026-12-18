from utils_common import *
from tqdm import tqdm
import PyFlyt.gym_envs
import gymnasium as gym
import d3rlpy
import pybullet as pb
import json

#Model that predicts dynamics epsilon
class DynamicsModel(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim = 256):
        super(DynamicsModel, self).__init__()
        self.fc1_state = nn.Linear(state_dim, hidden_dim)
        self.fc1_action = nn.Linear(action_dim, hidden_dim)
        self.fc2_state_action = nn.Linear(2 * hidden_dim, hidden_dim)
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, state_dim)
        
    def forward(self, state, action=None):
        if action is None:
            x = F.relu(self.fc1(state))
            x = F.relu(self.fc2(x))
        
        else:
            state_em = F.relu(self.fc1_state(state))
            action_em = F.relu(self.fc1_action(action))
            x = torch.cat([state_em, action_em], dim=1)
            x = F.relu(self.fc2_state_action(x))
        
        x = self.fc3(x)
        return x




class UncertaintyModel(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, max_action: float,
    state_idx: list, hidden_dim: int = 256, lr: float = 3e-4, num_models: int = 5,
     width: int = 2048, depth: int = 5, device = torch.device('cpu')):
        super(UncertaintyModel, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action

        self.state_idx = torch.tensor(state_idx, dtype=torch.long)
        self.state_idx_np = np.array(state_idx)

        self.hidden_dim = hidden_dim
        self.lr = lr

        self.num_models = num_models
        self.width = width
        self.depth = depth

        self.device = device

        #Dynamics Model
        self.models = [DynamicsModel(len(state_idx), action_dim, hidden_dim).to(device) for _ in range(num_models)]
        self.optims = [torch.optim.Adam(model.parameters(), lr = lr) for model in self.models]

        #Initialize Dataset Actions
        self.dataset_actions = None

    def _proj(self, x):
        if isinstance(x, np.ndarray):
            return x[..., self.state_idx_np]
        return x[..., self.state_idx.to(x.device)]

    def update(self, transition_minibatch: d3rlpy.dataset.TransitionMiniBatch):
        observations = torch.from_numpy(transition_minibatch.observations).float().to(self.device)
        actions = torch.from_numpy(transition_minibatch.actions).float().to(self.device)
        next_observations = torch.from_numpy(transition_minibatch.next_observations).float().to(self.device)

        observations = self._proj(observations)
        next_observations = self._proj(next_observations)

        model_index = np.random.randint(0, self.num_models)
        model = self.models[model_index]
        optim = self.optims[model_index]

        eps_actual = next_observations - observations
        eps_pred_1 = model(observations, actions)
        eps_pred_2 = model(observations)

        #Compute loss
        loss = F.mse_loss(eps_pred_1, eps_actual) + F.mse_loss(eps_pred_2, eps_actual)

        #Backprop
        optim.zero_grad()
        loss.backward()
        optim.step()
        return loss.item()

    def fit(self, replay_buffer: d3rlpy.dataset.ReplayBuffer, batch_size = 256, n_steps = int(1e5)):
        #Train the models
        losses = []
        for i in tqdm(range(n_steps)):
            #Sample a batch
            batch = replay_buffer.sample_transition_batch(batch_size)
            losses.append(self.update(batch))
        return float(np.mean(losses))
            # if (i+1)%5000 == 0:
            # print(f"Trained {(i+1)} Updates")

    def fit_dataset_action(self, actions: np.ndarray):
        self.dataset_actions = actions

    def sample_actions_dataset(self, n_actions):
        if self.dataset_actions is None:
            print("Dataset actions are not fitted yet")
            return None
        
        indices = np.random.choice(self.dataset_actions.shape[0], n_actions, replace=False)
        actions = self.dataset_actions[indices]

        return actions

    def get_uncertainty(self, state: torch.Tensor, action: torch.Tensor=None):
        state = self._proj(state)
        predictions = []
        with torch.no_grad():
            for i in range(self.num_models):
                predictions.append(self.models[i](state, action))

        predictions = torch.stack(predictions).permute(1,0,2)
        unc_matrix = torch.zeros((state.shape[0], self.num_models, self.num_models)).to(self.device)

        for k1  in range(self.num_models):
            for k2 in range(self.num_models):
                unc_matrix[:, k1, k2] = torch.norm(predictions[:, k1, :] - predictions[:, k2, :], dim = 1)

        uncertainties = unc_matrix.reshape(state.shape[0], -1).max(dim = 1)[0]
        return uncertainties

    def get_uncertainty_batched(self, state: torch.Tensor, batch_size = 1024):
        n_data = state.shape[0]
        n_batches = np.ceil(n_data/batch_size).astype(int)

        uncertainties = np.zeros(n_data)
        for i in range(n_batches):
            batch_states = state[i*batch_size:(i+1)*batch_size].to(self.device)
            uncertainties[i*batch_size:(i+1)*batch_size] = self.get_uncertainty(batch_states).cpu().numpy()

        return uncertainties

    def get_uncertain_action(self, state: np.ndarray, policy = 'uncertain-uniform'):
        num_samples = self.width
        depth = self.depth
        #Select a model at random
        model_indices = np.random.randint(0, self.num_models, size = num_samples)

        #Repeat the observations for num_samples times
        state = self._proj(state)
        state = np.repeat(state[None, :], num_samples, axis = 0)
        if 'uniform' in policy:
            actions = np.random.rand(num_samples,self.action_dim)*2*self.max_action - self.max_action
        elif 'dataset' in policy:
            actions = self.sample_actions_dataset(num_samples)
        else:
            raise NotImplementedError
        
        actions_orig = actions.copy()

        total_uncertainty = np.zeros(num_samples)
        for i in range(depth):
            state_t = torch.from_numpy(state).float().to(self.device)
            actions_t = torch.from_numpy(actions).float().to(self.device)

            next_state_ts = []
            with torch.no_grad():
                for i, model in enumerate(self.models):
                    next_state_ts.append((model(state_t, actions_t)+state_t).detach().cpu())

            next_state_ts = torch.stack(next_state_ts)
            uncertainty_matrices = np.zeros((num_samples, self.num_models, self.num_models))

            for i in range(self.num_models):
                for j in range(self.num_models):
                    sq_diff = (next_state_ts[i,:,:] - next_state_ts[j,:,:])**2
                    uncertainty_matrices[:,i,j] = sq_diff.sum(axis = 1).numpy()
            
            uncertainty_matrices = np.sqrt(uncertainty_matrices)
            uncertainty = uncertainty_matrices.max(axis = 1).max(axis = 1)

            total_uncertainty += uncertainty

            state_t = next_state_ts[model_indices, np.arange(num_samples), :]
            state = state_t.numpy()

        action = actions_orig[np.argmax(total_uncertainty)]
        return action

    def save(self, filename):
        for i in range(self.num_models):
            torch.save(self.models[i].state_dict(), filename + f"_{i}")
            torch.save(self.optims[i].state_dict(), filename + f"_{i}_optim")

    def load(self, filename, device = torch.device('cpu')):
        for i in range(self.num_models):
            self.models[i].load_state_dict(torch.load(filename + f"_{i}", map_location = device))
            self.optims[i].load_state_dict(torch.load(filename + f"_{i}_optim", map_location = device))



class Collector:
    def __init__(self, env: gym.Env, policy: d3rlpy.base.LearnableBase, unc_model: UncertaintyModel, config: argparse.Namespace):
        self.env = env
        self.policy = policy
        self.unc_model = unc_model

        #Collection Parameters
        self.num_samples = config.num_samples
        self.candidate_size = config.candidate_size
        self.selection_size = config.selection_size
        self.trajectory_size = config.trajectory_size
        self.config_trajectory_size = config.trajectory_size

        #Collection Strategy
        self.collection_method = config.collection_method
        self.collection_policy = config.collection_policy
        self.collection_epsilon = config.collection_epsilon

        #Early Stopping
        self.early_stop = config.es
        self.early_stop_threshold = 0.0

        #Uncertain-Policy Configuration
        self.up_threshold = float("inf")

        #Counters
        self.uncertain_actions = 0
        self.policy_actions = 0
        self.random_actions = 0
        self.n_train = 0

        #Extra Config
        self.up_percentile = config.up_percentile
        self.es_percentile = config.es_percentile
        self.pn_noise = config.pn_noise
        self.active_epsilon = config.active_epsilon

    def save_logs(self, prefix):
        sl, tl = self.selection_log, self.traj_log
        np.savez_compressed(f"{prefix}_selection.npz",
        branch=np.array([s["branch"] for s in sl]),
        cand_unc=np.stack([s["cand_unc"] for s in sl]),
        sel_states=np.stack([s["sel_states"] for s in sl]),
        sel_unc=np.stack([s["sel_unc"] for s in sl]),
        traj_size=np.array([s["traj_size"] for s in sl]))

        np.savez_compressed(f"{prefix}_trajectories.npz",
                            req_state=np.stack([t["req_state"] for t in tl]),
                            first_obs=np.stack([t["first_obs"] for t in tl]),
                            n_steps=np.array([t["n_steps"] for t in tl]),
                            ret=np.array([t["ret"] for t in tl]),
                            reason=np.array([t["reason"] for t in tl]),
                            start_unc=np.array([t["start_unc"] for t in tl]),)

        json.dump(dict(uncertain_actions=self.uncertain_actions,
                       policy_actions=self.policy_actions,
                       random_actions=self.random_actions,
                       n_train=self.n_train,
                       up_threshold=float(self.up_threshold),
                       early_stop_threshold=float(self.early_stop_threshold)),
                  open(f"{prefix}_collector.json", "w"), indent=2)

    def _collect_trajectory(self, state: np.ndarray, to_collect: int):
        n_collection = 0
        req_state = np.array(state, dtype=np.float32)
        ret = 0.0
        reason = ""
        #print(state)#ang (vel, pos), lin (vel, pos), action, aux_state
        #0,1,2   3,4,5,6      7,8,9  ,10,11,12  13,14,15,16  17,18,19,20
        active_rl_override = True
        adaptive_train_flag = False
        pos_orn_flag = 1
        flag = 0
        mode = 2
        lower_bound = 0.0
        upper_bound = 80*(3.14/180)
        flight_dome_size = 150
        reward_flag = 0
        Z = 10.0
        #print(f"Ang Vel {state[0]}, {state[1]}, {state[2]}")
        #print(f"Ang Pos {state[3]}, {state[4]}, {state[5]} {state[6]}")
        #print(f"Lin Vel {state[7]}, {state[8]}, {state[9]}")
        #print(f"Lin Pos {state[10]}, {state[11]}, {state[12]}")
        start_pos_dict = {"x": state[10], "y": state[11], "z": state[12]}
        start_orn_dict = {"r": state[3], "p": state[4], "y": state[5], "a": state[6]}
        goal_state_dict = {"x": 0.0, "y": 0.0, "z": Z}
        sparse_reward = 0

        R = np.array(pb.getMatrixFromQuaternion(state[3:7])).reshape(3, 3)
        lin_vel_w = R @ state[7:10]
        ang_vel_w = R @ state[0:3]

        start_lin_vel_dict = {"vx": lin_vel_w[0],
                              "vy": lin_vel_w[1],
                              "vz": lin_vel_w[2],}

        start_ang_vel_dict = {"wx": ang_vel_w[0],
                              "wy": ang_vel_w[1],
                              "wz": ang_vel_w[2],}
        
        env = gym.make("PyFlyt/QuadX-Hover-v4",
            active_rl_override=active_rl_override,
            adaptive_train_flag=adaptive_train_flag,
            pos_orn_flag=pos_orn_flag,
            flag=flag,
            mode=mode,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            flight_dome_size=flight_dome_size,
            sparse_reward=sparse_reward,
            max_duration_seconds=10,
            start_pos_dict=start_pos_dict,
            start_orn_dict=start_orn_dict,
            goal_state_dict=goal_state_dict,
            start_lin_vel_dict=start_lin_vel_dict,
            start_ang_vel_dict=start_ang_vel_dict,
        )
        #sim_state = get_sim_state(self.env, state)
        #self.env.sim.set_state(sim_state)
        obs, _ = env.reset()
        state = obs
        first_obs = np.array(obs, dtype=np.float32)
        start_unc = self.unc_model.get_uncertainty(torch.from_numpy(first_obs.reshape(1,
                                                                          -1)).to(self.unc_model.device)).item()
        current_unc = float("inf")

        #Collect Trajectory
        done = False
        while not done:
            #RANDOM: Pick actions randomly (Uniformly)
            if 'random' in self.collection_policy:
                action = env.action_space.sample()
                self.random_actions += 1

            #POLICY: Pick actions from the policy
            elif 'policy' in self.collection_policy:
                action = self.policy.sample_action(state.reshape(1,-1)).reshape(-1)
                self.policy_actions += 1

            #UNCERTAIN: Pick actions from the uncertainty model based on epsilon greedy
            elif 'uncertain' in self.collection_policy:
                if np.random.rand() < self.collection_epsilon:
                    action = self.unc_model.get_uncertain_action(state, policy = self.collection_policy)
                    self.uncertain_actions += 1
                else:
                    action = self.policy.sample_action(state.reshape(1,-1)).reshape(-1)
                    self.policy_actions += 1
            #UP: Pick based on combination of uncertainty and policy depending on threshold
            elif 'up' in self.collection_policy:
                current_unc = self.unc_model.get_uncertainty(torch.from_numpy(state.reshape(1,-1)).float().to(self.unc_model.device)).item()
                if current_unc <= self.up_threshold:
                    action = self.policy.sample_action(state.reshape(1,-1)).reshape(-1)
                    self.policy_actions += 1
                else:
                    action = self.unc_model.get_uncertain_action(state, policy = self.collection_policy)
                    self.uncertain_actions += 1
            elif 'pn' in self.collection_policy:
                if np.random.rand() < self.collection_epsilon:
                    state_r = state.reshape(1,-1)
                    state_r = np.repeat(state_r, self.unc_model.width, axis = 0)
                    noise = np.random.randn(self.unc_model.width, self.unc_model.action_dim)*self.pn_noise
                    sampled_actions = torch.from_numpy(self.policy.sample_action(state_r) + noise).float().clip(-self.unc_model.max_action, self.unc_model.max_action).to(self.unc_model.device)
                    state_r = torch.from_numpy(state_r).float().to(self.unc_model.device)
                    unc = self.unc_model.get_uncertainty(state_r, sampled_actions).cpu()

                    action = sampled_actions[np.argmax(unc)].cpu().numpy().reshape(-1)
                    self.uncertain_actions += 1
                else:
                    action = self.policy.sample_action(state.reshape(1,-1)).reshape(-1)
                    self.policy_actions += 1

            else:
                raise ValueError
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            ret += float(reward)
            if(terminated or truncated):
                done = True
                reason = "terminated" if terminated else "truncated"
                #print("HI")
                #print("Terminated: ", terminated)
                #print("Truncated: ", truncated)
            else:
                done = False
            episode_terminal = done

            to_collect -= 1
            n_collection += 1

            #Already collected enough -> STOP
            if to_collect <= 0:
                episode_terminal = True
                reason = reason or "budget"

            #Early Stopping -> CHECK Threshold -> STOP
            if self.early_stop:
                current_unc = self.unc_model.get_uncertainty(torch.from_numpy(state.reshape(1,-1)).float().to(self.unc_model.device)).item()
                if current_unc < self.early_stop_threshold:
                    print("Early Stop!")
                    episode_terminal = True
                    reason = reason or "early_stop"

            #Trajectory Limit reached -> STOP
            if n_collection >= self.trajectory_size:
                episode_terminal = True
                reason = reason or "traj_limit"

            #self.collection_buffer.append(state, action, reward, done, episode_terminal)
            self.collection_buffer.append(state, action, reward)
            state = next_state

            if self.current_buffer is not None and self.collection_buffer.size() >= 128:
                current_batch = self.current_buffer.sample_transition_batch(batch_size = 256 + 128)
                collection_batch = self.collection_buffer.sample_transition_batch(batch_size = 128)

                mixed_batch = d3rlpy.dataset.TransitionMiniBatch.from_transitions(collection_batch.transitions + current_batch.transitions)
                self.unc_model.update(mixed_batch)
                self.n_train += 1

            if episode_terminal:
                self.collection_buffer.clip_episode(terminated)
                break
        #print("Trajectory_Size", n_collection)
        env.close()
        self.traj_log.append(dict(req_state=req_state, first_obs=first_obs,
                                  n_steps=n_collection, ret=ret, reason=reason,
                                  start_unc=start_unc))
        return n_collection


    def collect(self, states: torch.Tensor, current_dataset: d3rlpy.dataset.MDPDataset = None):
        current_buffer = d3rlpy.dataset.InfiniteBuffer()
        self.current_buffer = d3rlpy.dataset.ReplayBuffer(buffer=current_buffer, env=self.env, episodes=current_dataset.episodes, cache_size=40000000) if current_dataset else None
        collection_buffer = d3rlpy.dataset.InfiniteBuffer()
        self.collection_buffer = d3rlpy.dataset.ReplayBuffer(buffer=collection_buffer,
                    env=self.env,
                    cache_size=10000000,
                    )
        
        #Reset Counters
        self.uncertain_actions = 0
        self.policy_actions = 0
        self.random_actions = 0
        self.n_train = 0

        self.selection_log = []
        self.traj_log = []

        #REPORT UNCERTAINTY METRIC STATISTICS FOR states
        if current_dataset:
            uncertainties = self.unc_model.get_uncertainty_batched(torch.from_numpy(current_dataset.observations).float())
        uncertainties = self.unc_model.get_uncertainty_batched(states)

        #Set the early stop thresold to 99 percentile
        self.up_threshold = np.percentile(uncertainties, self.up_percentile)
        self.early_stop_threshold = np.percentile(uncertainties, self.es_percentile)

        print(f"UPThresh: {self.up_threshold}  ESThresh: {self.early_stop_threshold}")
        

        #Collection Counters
        to_collect = self.num_samples
        n_collection = 0

        #Collection Arrays

        while to_collect>0:
            #print("Number collected", n_collection)
            #print("Yet to be collected", to_collect)
            #Sample Candidate States
            candidate_states = states[np.random.permutation(states.shape[0])[:self.candidate_size]].to(self.unc_model.device)
            cand_unc = self.unc_model.get_uncertainty(candidate_states).cpu().numpy()

            #ACTIVE: Pick the most uncertain states
            if self.collection_method == 'active':
                #Do epsilon greedy
                if np.random.rand() < self.active_epsilon:
                    uncertainty = self.unc_model.get_uncertainty(candidate_states)
                    selected_indices = torch.argsort(uncertainty, descending=True)[:self.selection_size]
                    selected_states = candidate_states[selected_indices]
                    self.trajectory_size = self.config_trajectory_size
                    branch = 'greedy'
                else:
                    if np.random.rand() < 0.5:
                        selected_states = candidate_states[:self.selection_size]
                        self.trajectory_size = self.config_trajectory_size
                        branch = 'dataset_random'
                    else:
                        selected_states = torch.from_numpy(np.stack([(self.env.reset())[0] for _ in range(self.selection_size)])).float()
                        self.trajectory_size = 1000
                        branch = 'env_reset'

            #RANDOM: Pick the first states
            elif self.collection_method == 'random':
                selected_states = candidate_states[:self.selection_size]
                self.trajectory_size = self.config_trajectory_size
                branch = 'random'

            #INITIAL: Pick the initial states
            elif self.collection_method == 'initial':
                selected_states = torch.from_numpy(np.stack([(self.env.reset())[0] for _ in range(self.selection_size)])).float()
                branch = 'initial'
            else:
                raise ValueError
           
            sel_unc = self.unc_model.get_uncertainty(selected_states.to(self.unc_model.device)).cpu().numpy()
            self.selection_log.append(dict(branch=branch, cand_unc=cand_unc,
                                           sel_states=selected_states.cpu().numpy().astype(np.float32),
                                           sel_unc=sel_unc,
                                           traj_size=self.trajectory_size))

            for i in range(self.selection_size):
                state = selected_states[i].cpu().numpy()

                n_col = self._collect_trajectory(state, to_collect)
                to_collect -= n_col
                n_collection += n_col



                print(f"[ACTIVE UTIL] Collected: {n_collection} | RA: {self.random_actions} | PA: {self.policy_actions} | UA: {self.uncertain_actions} | Trained: {self.n_train}")

                if to_collect<=0:
                    break
            

        print(f"[ACTIVE UTIL] Total Collection: {n_collection} | RA: {self.random_actions} | PA: {self.policy_actions} | UA: {self.uncertain_actions} | Trained: {self.n_train}")

        #Create d3rlpy dataset
        #collected_dataset = self.collection_buffer.to_mdp_dataset()
        return self.collection_buffer




    

