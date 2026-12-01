import torch
from mjlab.envs import ManagerBasedRlEnv
from reaching_env_cfg import make_ur5e_reaching_env_cfg, COMMAND_NAME
env = ManagerBasedRlEnv(cfg=make_ur5e_reaching_env_cfg(4), device="cpu")
env.reset()
for _ in range(5):
    env.step(torch.zeros(4, env.action_manager.total_action_dim))
cmd = env.command_manager.get_term(COMMAND_NAME)
ee = cmd._ee_pos_w()
print("origins   :", env.scene.env_origins.tolist())
print("ee - orig :", (ee - env.scene.env_origins).tolist())   # expect ~[-0.13, 0.49, 0.49] in EVERY row
print("tgt - orig:", (cmd.target_pos - env.scene.env_origins).tolist())
print("dist      :", cmd.metrics["position_error"].tolist())
