import torch
c = torch.load('models/saved/exp_20260412_003330/best_model.pth', map_location='cpu', weights_only=False)
state = c['model_state_dict'] if 'model_state_dict' in c else c
for k, v in state.items():
    if 'classifier' in k:
        print(f"{k}: {v.shape}")
