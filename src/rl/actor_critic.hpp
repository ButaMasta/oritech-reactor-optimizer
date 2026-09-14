// src/rl/actor_critic.hpp
#pragma once
#include <torch/torch.h>

namespace reactor_optimizer::rl {

struct ActorCriticOutput {
    torch::Tensor action_logits; // [Batch, 8 * W * H]
    torch::Tensor state_value;   // [Batch, 1]
};

class ActorCriticImpl : public torch::nn::Module {
private:
    torch::nn::Conv2d conv1{nullptr};
    torch::nn::Conv2d conv2{nullptr};

    torch::nn::Conv2d actor_head{nullptr};
    torch::nn::AdaptiveAvgPool2d critic_pool{nullptr};
    torch::nn::Linear critic_fc{nullptr};

public:
    ActorCriticImpl(int in_channels = 8, int num_block_types = 8);

    ActorCriticOutput forward(torch::Tensor x);
};

TORCH_MODULE(ActorCritic);

}; // namespace reactor_optimizer::rl