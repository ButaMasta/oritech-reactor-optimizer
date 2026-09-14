// src/rl/ppo_trainer.hpp
#pragma once
#include <torch/torch.h>
#include "rl/actor_critic.hpp"
#include "rl/rollout_buffer.hpp"

namespace reactor_optimizer::rl {

class PPOTrainer {
private:
    std::shared_ptr<torch::optim::Adam> optimizer;

    // PPO Hyperparameters.
    float learning_rate = 3e-4f;
    float clip_ratio = 0.2f;
    float value_coef = 0.5f;
    float entropy_coef = 0.05f;

public:
    PPOTrainer(ActorCritic& model, float learning_rate = 3e-4,
               float clip = 0.2f, float v_coef = 0.5f, float ent_coef = 0.05f);

    void update(ActorCritic& model, RolloutBuffer& buffer);

    void set_entropy(float new_ent_coef) {
        entropy_coef = new_ent_coef;
    }
    float get_entropy() {
        return entropy_coef;
    }
    void set_learning_rate(float lr) {
        for (auto& group : optimizer->param_groups()) {
            static_cast<torch::optim::AdamOptions&>(group.options()).lr(lr);
        }
    }
    float get_starting_learning_rate() {
        return learning_rate;
    }
};

}; // namespace reactor_optimizer::rl