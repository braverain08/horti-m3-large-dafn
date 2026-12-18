"""Final DAFN-T architecture derived from the released checkpoint.

The released checkpoint (dafn_t_dim128_best.pth) uses:
- FAM: single Linear+BatchNorm per modality (keys: fam_vis.fc, fam_vis.bn)
- MRDS: learnable gamma scaling per modality (keys: mrds_vis.gamma)
- GRU: hidden_size=80 (not equal to FAM dim=128)
- Classifier: single linear layer

The final revision uses the same fusion architecture with a 6-variable climate
branch and a seven-class treatment classifier. Keep the 10-variable default so
the released checkpoint remains loadable for retrospective audit scripts.
"""
import torch
import torch.nn as nn


class _FAM_V1(nn.Module):
    """Single Linear + BatchNorm, storing submodules as .fc and .bn."""
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        self.bn = nn.BatchNorm1d(output_dim)

    def forward(self, x):
        return self.bn(self.fc(x))


class DAFN_T_Checkpoint(nn.Module):
    """Matches the checkpoint architecture exactly."""
    def __init__(self, window_size=5, fam_dim=128, gru_hidden=80,
                 agronomic_dim=10, sensor_dim=6, num_classes=2, use_sensor=False,
                 use_mrds=True, use_gru=True, use_vision=True, use_climate=True):
        super().__init__()
        self.window_size = window_size
        self.use_sensor = use_sensor
        self.use_mrds = use_mrds
        self.use_gru = use_gru
        self.use_vision = use_vision
        self.use_climate = use_climate

        if use_vision:
            self.fam_vis = _FAM_V1(2048, fam_dim)
        if use_climate:
            self.fam_agro = _FAM_V1(agronomic_dim, fam_dim)
        if use_sensor:
            self.fam_sensor = _FAM_V1(sensor_dim, fam_dim)

        # MRDS with learnable gamma per modality
        # ParameterDict stores gamma as .gamma to match checkpoint keys
        if use_mrds:
            self.mrds_vis = nn.ParameterDict(
                {'gamma': nn.Parameter(torch.tensor(1.0))})
            self.mrds_agro = nn.ParameterDict(
                {'gamma': nn.Parameter(torch.tensor(1.0))})
            self.mrds_sensor = nn.ParameterDict(
                {'gamma': nn.Parameter(torch.tensor(1.0))})

        if use_gru:
            self.gru = nn.GRU(fam_dim, gru_hidden, batch_first=True)
            classifier_input = gru_hidden
        else:
            classifier_input = fam_dim
        self.classifier = nn.Linear(classifier_input, num_classes)

    def forward(self, image_seq, agronomic_seq, sensor_seq=None):
        B, T = image_seq.shape[:2]
        weight_list = []
        enhanced_list = []

        for t in range(T):
            aligned = []
            if self.use_vision:
                aligned.append(self.fam_vis(image_seq[:, t, :]))
            if self.use_climate:
                aligned.append(self.fam_agro(agronomic_seq[:, t, :]))
            if self.use_sensor and sensor_seq is not None:
                aligned.append(self.fam_sensor(sensor_seq[:, t, :]))

            if self.use_mrds:
                energies = []
                feature_index = 0
                if self.use_vision:
                    energies.append(
                        torch.norm(aligned[feature_index], p=2, dim=1) * self.mrds_vis['gamma']
                    )
                    feature_index += 1
                if self.use_climate:
                    energies.append(
                        torch.norm(aligned[feature_index], p=2, dim=1) * self.mrds_agro['gamma']
                    )
                    feature_index += 1
                if self.use_sensor and sensor_seq is not None:
                    energies.append(
                        torch.norm(aligned[feature_index], p=2, dim=1) * self.mrds_sensor['gamma']
                    )
                all_e = torch.stack(energies, dim=1)
                w_norm = torch.sigmoid(all_e)
                w_norm = w_norm / (w_norm.sum(dim=1, keepdim=True) + 1e-8)
                fused = sum(w_norm[:, i:i+1] * feature for i, feature in enumerate(aligned))
            else:
                w_norm = torch.full(
                    (B, len(aligned)),
                    1.0 / len(aligned),
                    device=image_seq.device,
                    dtype=aligned[0].dtype,
                )
                fused = sum(feature / len(aligned) for feature in aligned)
            weight_list.append(w_norm)
            enhanced_list.append(fused)

        enhanced_seq = torch.stack(enhanced_list, dim=1)
        if self.use_gru:
            gru_out, _ = self.gru(enhanced_seq)
            last_out = gru_out[:, -1, :]
        else:
            last_out = enhanced_seq.mean(dim=1)
        logits = self.classifier(last_out)
        return logits, weight_list


def load_dafn_t(path):
    sd = torch.load(path, map_location='cpu')
    model = DAFN_T_Checkpoint(
        window_size=5, fam_dim=128, gru_hidden=80,
        num_classes=2, use_sensor=False,
    )
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model
