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

from .research_env import AtomicFabricationEnv
from .research_config import FabricationConfig, RelativeBeam, Specimen
from .goals import FabricationGoal

__all__ += ["AtomicFabricationEnv", "FabricationConfig", "FabricationGoal", "RelativeBeam", "Specimen"]
from .actions import CompactBeamActions
from .probe import beam_orientations

__all__ += ["CompactBeamActions", "beam_orientations"]

from .hackathon import make_hackathon_env
__all__ += ["make_hackathon_env"]
