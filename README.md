# <cenver> **Atari DQN Experiments with Pong and Breakout**

This repository contains experiments on training Deep Q-Network (DQN) agents for Atari Pong and Breakout using Stable-Baselines3. The project focuses on how core hyperparameters affect learning dynamics and final performance, with particular attention to learning rate, replay configuration, target network updates, exploration schedule, and batch size. Stable-Baselines3 describes DQN as a value-based method that stabilizes learning through replay buffers and target networks, and its implementation notes that many default choices are inherited from the original DQN literature, with some optimizer-related updates in the library implementation.

### **Project goals**

The main goal of the project is to compare how a baseline DQN agent behaves on two classic Atari benchmarks and to identify which hyperparameters have the strongest effect on reward growth and training stability. The experiments were designed around practical configurations used in Stable-Baselines3 and RL Baselines3 Zoo, which provide working Atari settings and pretrained agents for environments such as Pong and Breakout.

### **Environments**

The experiments use Atari Pong and Breakout with convolutional policies (CnnPolicy) and standard DQN training loops. Both games are common evaluation tasks in the deep reinforcement learning literature, and the original Nature DQN paper used a shared Atari setup across multiple games rather than tuning a fully separate algorithm for each title.

### **Method**
The agent is trained with Stable-Baselines3 DQN using experience replay, a target network, epsilon-greedy exploration, and periodic evaluation. According to the Stable-Baselines3 documentation, the key DQN controls include learning_rate, buffer_size, learning_starts, batch_size, train_freq, gradient_steps, target_update_interval, exploration_fraction, and exploration_final_eps.

The experiments compare several settings while keeping the rest of the pipeline fixed:

+ Fixed versus linearly decaying learning rate.
+ Different target network update intervals.
+ Different replay and exploration settings.
+ batch_size=32 versus batch_size=64 for Breakout.

### **Main findings**
The experiments show that a fixed learning rate around 1e-4 works better than a schedule that decays the learning rate almost to zero by the end of training. In the Breakout runs, aggressive decay reduced the agent's ability to continue improving in the later training phase, while a fixed learning rate preserved learning progress and led to higher final rewards; this is broadly consistent with the practical Atari configurations published in RL Zoo and Hugging Face model cards for SB3 DQN agents.

Another important result is that increasing the mini-batch size from 32 to 64 improved Breakout performance substantially under the same learning rate. A larger batch can reduce the variance of gradient estimates, which helps produce more stable parameter updates; this relationship between batch size and optimization stability is also discussed in work on batch-size effects in deep reinforcement learning.

Across the Pong and Breakout experiments, the most influential dependency was the interaction between learning rate and batch size. The epsilon-greedy schedule with exploration_fraction ≈ 0.1 and exploration_final_eps ≈ 0.01 was already strong enough to support learning, while changes to exploration did not appear to matter as much as choosing a stable update regime with a suitable learning rate, replay configuration, and batch size.

### **Practical conclusion**
For classical DQN on Atari in Stable-Baselines3, the most effective strategy in these experiments was to keep a reasonably strong fixed learning rate, use a large enough replay buffer, choose a stable target update interval, and avoid decaying the optimizer step size to near zero too early. In Breakout, increasing batch size from 32 to 64 provided the clearest gain among the tested changes, suggesting that smoother gradient estimates were more useful than aggressive learning-rate decay in the given training budget.

### **Installation** 
Create and activate a Python 3.12.9 virtual environment.

Install the project dependencies.
Make sure Atari environments and the required ROM support are available in Gymnasium / ALE.

```bush
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
Example training command
```

References in the project context

The main methodological reference for the project is the original DQN paper by Mnih et al., which established the Atari benchmark setup and the core DQN training recipe​. For implementation and reproducible practical settings, the most relevant references are the Stable-Baselines3 DQN documentation, the RL Baselines3 Zoo hyperparameter files, and the pretrained Hugging Face model cards for Pong and Breakout