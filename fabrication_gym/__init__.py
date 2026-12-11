"""Train agents to construct custom silicon patterns on a graphene site graph."""
from gymnasium.envs.registration import register as _register, registry as _registry

from .environments.design import RunSettings, StructureDesign
from .environments.fabrication import FabricationEnv

__all__ = ["FabricationEnv", "StructureDesign", "RunSettings"]

for _env_id, _entry_point in {
    "fabrication_gym/Fabrication-v0": "fabrication_gym.environments.fabrication:FabricationEnv",
    "fabrication_gym/AtomicFabrication-v0": "fabrication_gym.environments.atomistic:AtomicFabricationEnv",
    "fabrication_gym/ContinuousControl-v0": "fabrication_gym.environments.continuous_control:ContinuousControlEnv",
}.items():
    if _env_id not in _registry:
        _register(id=_env_id, entry_point=_entry_point)
