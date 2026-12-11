import pytest
from fabrication_gym.evaluation.structure_rewards import StructureRewards


def test_reward_components_and_no_partial_or_invalid_completion():
    w = StructureRewards()
    progress = w.terms(3,2,0,1,False,2,0,False)
    assert progress == dict(distance=1., occupancy=.5, completion=0., exposure=-.16, damage=0., invalid=0.)
    assert w.terms(1,0,0,1,True,1,0,False)["completion"] == 6.
    for damage, invalid in ((1,False),(0,True)):
        terms = w.terms(1,0,0,1,True,1,damage,invalid)
        assert terms["completion"] == terms["occupancy"] == terms["distance"] == 0
        assert sum(terms.values()) < 0
    with pytest.raises(ValueError):
        StructureRewards(damage=-1)
