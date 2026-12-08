from .environment import GrapheneBeamEnv
from .fabrication_3d import Fabrication3DEnv
from .structure_env import GrapheneStructureEnv

from .multislice import MultisliceTransport
from .microscope import ADFCamera
from .probe import ScanningProbe
from .thermal import ThermalPath

__all__ = ["GrapheneStructureEnv", "GrapheneBeamEnv", "Fabrication3DEnv", "ScanningProbe", "ThermalPath", "ADFCamera", "MultisliceTransport"]


# The Box actuator has its own Gym ID and policy schema.
from gymnasium.envs.registration import register, registry
if "graphene_rl/ContinuousControl-v0" not in registry:
    register(id="graphene_rl/ContinuousControl-v0", entry_point="graphene_rl.continuous_control:ContinuousControlEnv")

if "graphene_rl/AtomicFabrication-v0" not in registry:
    register(id="graphene_rl/AtomicFabrication-v0", entry_point="graphene_rl.research_env:AtomicFabricationEnv")

from .goals import FabricationGoal

__all__ += ["AtomicFabricationEnv", "FabricationConfig", "FabricationGoal", "RelativeBeam", "Specimen"]
from .actions import CompactBeamActions
from .probe import beam_orientations

__all__ += ["CompactBeamActions", "beam_orientations"]

__all__ += ["make_hackathon_env"]

from .custom_env import CustomFabricationEnv
from .design import RunSettings, StructureDesign

if "graphene_rl/CustomFabrication-v0" not in registry:
    register(id="graphene_rl/CustomFabrication-v0", entry_point="graphene_rl.custom_env:CustomFabricationEnv")

__all__ += ["CustomFabricationEnv", "RunSettings", "StructureDesign"]


# These historical exports use the optional atomistic stack. Keep their original
# import paths while letting the site-graph environment run independently.
_PHYSICS_MODULES = {
    "AtomicFabricationEnv": "research_env",
    "FabricationConfig": "research_config",
    "RelativeBeam": "research_config",
    "Specimen": "research_config",
    "make_hackathon_env": "hackathon",
}


def __getattr__(name):
    if name not in _PHYSICS_MODULES:
        raise AttributeError(name)
    from importlib import import_module
    value = getattr(import_module(f".{_PHYSICS_MODULES[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
