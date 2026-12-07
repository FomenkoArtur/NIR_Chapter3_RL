"""Three-phase optimization core for the autonomous H4 CNN hypothesis.

Environment rollout collection is intentionally kept separate: callers must
provide profile IDs, privileged signatures, teacher labels, and on-policy PPO
transitions produced by the preregistered level-0/1/2 collectors.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as functional

from h4_policy import H4CNN

_BATCH_KEYS = ("history", "privileged_z", "expert_raw", "rollout_raw",
               "old_log_prob", "advantages", "returns")


def _validate_batch(batch, model):
    required = set(_BATCH_KEYS)
    missing = required.difference(batch)
    if missing:
        raise ValueError(f"training batch missing fields: {sorted(missing)}")
    count = batch["history"].shape[0]
    expected = {
        "history": (count, 16, model.window),
        "privileged_z": (count, model.latent_dim),
        "expert_raw": (count, 8),
        "rollout_raw": (count, 8),
        "old_log_prob": (count,),
        "advantages": (count,),
        "returns": (count,),
    }
    for key, shape in expected.items():
        if batch[key].shape != shape:
            raise ValueError(f"{key} must have shape {shape}, got {tuple(batch[key].shape)}")
        if not torch.isfinite(batch[key]).all():
            raise ValueError(f"{key} contains non-finite values")


def _ppo_terms(model, output, batch, clip=0.2, value_weight=0.5):
    distribution = model.distribution(output)
    new_log_prob = distribution.log_prob(batch["rollout_raw"]).sum(dim=1)
    ratio = torch.exp(torch.clamp(new_log_prob - batch["old_log_prob"], -20.0, 20.0))
    advantage = batch["advantages"]
    policy_loss = -torch.minimum(ratio * advantage,
                                 torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantage).mean()
    value_loss = functional.mse_loss(output["value"], batch["returns"])
    entropy = distribution.entropy().sum(dim=1).mean()
    total = policy_loss + value_weight * value_loss
    return total, policy_loss.detach(), value_loss.detach(), entropy.detach()


class H4ThreePhaseTrainer:
    """Explicit phase transitions for privileged learning, DAgger, and PPO."""

    def __init__(self, model: H4CNN, device="cpu", learning_rate=3e-4,
                 imitation_weight=1.0, latent_weight=0.1, ppo_clip=0.2):
        self.model = model.to(device)
        self.device = torch.device(device)
        self.learning_rate = float(learning_rate)
        self.imitation_weight = float(imitation_weight)
        self.latent_weight = float(latent_weight)
        self.ppo_clip = float(ppo_clip)
        if min(self.learning_rate, self.imitation_weight, self.latent_weight) <= 0.0:
            raise ValueError("learning rate and phase loss weights must be positive")
        self.phase = None
        self.optimizer = None

    def _set_trainable(self, phase):
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        if phase in ("privileged", "adaptation"):
            encoder = (self.model.conv1, self.model.norm1, self.model.conv2,
                       self.model.norm2, self.model.residual, self.model.latent_head)
            for module in encoder:
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
        if phase in ("privileged", "policy"):
            for module in (self.model.actor, self.model.critic, self.model.pi_linear):
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
            self.model.log_std.requires_grad_(True)
        self.optimizer = torch.optim.Adam(
            [parameter for parameter in self.model.parameters() if parameter.requires_grad],
            lr=self.learning_rate)
        self.phase = phase

    def privileged_update(self, batch):
        """Phase A: privileged expert imitation, PPO, and auxiliary ID loss."""
        if self.phase != "privileged":
            self._set_trainable("privileged")
        batch = {key: batch[key].to(self.device) for key in _BATCH_KEYS}
        _validate_batch(batch, self.model)
        output = self.model(batch["history"], batch["privileged_z"])
        imitation = functional.mse_loss(output["mean"], batch["expert_raw"])
        ppo, policy_loss, value_loss, entropy = _ppo_terms(
            self.model, output, batch, clip=self.ppo_clip)
        latent = functional.mse_loss(output["estimated_z"], batch["privileged_z"])
        loss = self.imitation_weight * imitation + ppo + self.latent_weight * latent - 0.001 * entropy
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 1.0)
        self.optimizer.step()
        return {"loss": float(loss.detach()), "imitation": float(imitation.detach()),
                "policy": float(policy_loss), "value": float(value_loss),
                "latent": float(latent.detach()), "entropy": float(entropy)}

    def privileged_imitation_update(self, batch):
        """Phase A warm start: expert regression and privileged system-ID loss."""
        if self.phase != "privileged":
            self._set_trainable("privileged")
        batch = {key: batch[key].to(self.device) for key in _BATCH_KEYS}
        _validate_batch(batch, self.model)
        output = self.model(batch["history"], batch["privileged_z"])
        imitation = functional.mse_loss(output["mean"], batch["expert_raw"])
        latent = functional.mse_loss(output["estimated_z"], batch["privileged_z"])
        loss = self.imitation_weight * imitation + self.latent_weight * latent
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 1.0)
        self.optimizer.step()
        return {"loss": float(loss.detach()), "imitation": float(imitation.detach()),
                "latent": float(latent.detach())}

    def privileged_ppo_update(self, batch):
        """Phase A policy optimization after the expert warm start."""
        if self.phase != "privileged":
            self._set_trainable("privileged")
        batch = {key: batch[key].to(self.device) for key in _BATCH_KEYS}
        _validate_batch(batch, self.model)
        output = self.model(batch["history"], batch["privileged_z"])
        ppo, policy_loss, value_loss, entropy = _ppo_terms(
            self.model, output, batch, clip=self.ppo_clip)
        latent = functional.mse_loss(output["estimated_z"], batch["privileged_z"])
        loss = ppo + self.latent_weight * latent - 0.001 * entropy
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 1.0)
        self.optimizer.step()
        return {"loss": float(loss.detach()), "policy": float(policy_loss),
                "value": float(value_loss), "latent": float(latent.detach()),
                "entropy": float(entropy)}

    def adaptation_update(self, batch):
        """Phase B: DAgger labels and latent-ID loss on current-policy trajectories.

        The actor/critic are frozen. Only the history encoder and latent head
        adapt, while action labels come from the expert queried on policy states.
        """
        if self.phase != "adaptation":
            self._set_trainable("adaptation")
        batch = {key: batch[key].to(self.device) for key in _BATCH_KEYS}
        _validate_batch(batch, self.model)
        output = self.model(batch["history"])
        imitation = functional.mse_loss(output["mean"], batch["expert_raw"])
        latent = functional.mse_loss(output["estimated_z"], batch["privileged_z"])
        loss = self.imitation_weight * imitation + self.latent_weight * latent
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 1.0)
        self.optimizer.step()
        return {"loss": float(loss.detach()), "dagger_imitation": float(imitation.detach()),
                "latent": float(latent.detach())}

    def policy_update(self, batch):
        """Phase C: PPO with the learned history encoder frozen."""
        if self.phase != "policy":
            self._set_trainable("policy")
        batch = {key: batch[key].to(self.device) for key in _BATCH_KEYS}
        _validate_batch(batch, self.model)
        output = self.model(batch["history"])
        loss, policy_loss, value_loss, entropy = _ppo_terms(
            self.model, output, batch, clip=self.ppo_clip)
        loss = loss - 0.001 * entropy
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 1.0)
        self.optimizer.step()
        return {"loss": float(loss.detach()), "policy": float(policy_loss),
                "value": float(value_loss), "entropy": float(entropy)}

    def save_checkpoint(self, path, metadata):
        """Atomically save a plain state dict and auditable metadata."""
        if not isinstance(metadata, dict) or not metadata:
            raise ValueError("checkpoint metadata must be a nonempty dictionary")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "h4-autonomous-cnn-v2",
            "model_config": {"window": self.model.window, "latent_dim": self.model.latent_dim,
                             "hidden": self.model.hidden, "du_max": self.model.du_max,
                             "pi_deadband": self.model.pi_deadband,
                             "actuator_only": self.model.actuator_only},
            "state_dict": {key: value.detach().cpu() for key, value in self.model.state_dict().items()},
            "metadata": metadata,
            "training_phase": self.phase,
            "optimizer_state": None if self.optimizer is None else self.optimizer.state_dict(),
            "torch_cpu_rng_state": torch.get_rng_state(),
            "torch_cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                         dir=destination.parent)
        os.close(fd)
        try:
            with open(temporary, "wb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return destination

    def load_checkpoint(self, path, expected_config=None):
        """Restore model, phase optimizer, and RNG state from an atomic state-dict file."""
        payload = torch.load(path, map_location=self.device, weights_only=True)
        if not isinstance(payload, dict) or payload.get("schema") != "h4-autonomous-cnn-v2":
            raise ValueError("checkpoint is not a supported H4 state-dict file")
        config = payload.get("model_config")
        current = {"window": self.model.window, "latent_dim": self.model.latent_dim,
                   "hidden": self.model.hidden, "du_max": self.model.du_max,
                   "pi_deadband": self.model.pi_deadband,
                   "actuator_only": self.model.actuator_only}
        if "actuator_only" not in config:
            current.pop("actuator_only")
        if config != current:
            raise ValueError("checkpoint model configuration does not match the trainer")
        if expected_config is not None and payload.get("metadata", {}).get("config_hash") != expected_config:
            raise ValueError("checkpoint config hash does not match the requested run")
        self.model.load_state_dict(payload["state_dict"], strict=True)
        phase = payload.get("training_phase")
        if phase is not None:
            if phase not in ("privileged", "adaptation", "policy"):
                raise ValueError(f"unsupported checkpoint phase: {phase}")
            self._set_trainable(phase)
            optimizer_state = payload.get("optimizer_state")
            if optimizer_state is None:
                raise ValueError("checkpoint is missing optimizer state required for resume")
            self.optimizer.load_state_dict(optimizer_state)
        cpu_state = payload.get("torch_cpu_rng_state")
        if cpu_state is not None:
            torch.set_rng_state(cpu_state.cpu())
        cuda_states = payload.get("torch_cuda_rng_states", [])
        if cuda_states and torch.cuda.is_available():
            if len(cuda_states) != torch.cuda.device_count():
                raise ValueError("checkpoint CUDA RNG state count differs from available devices")
            torch.cuda.set_rng_state_all(cuda_states)
        return payload.get("metadata", {})