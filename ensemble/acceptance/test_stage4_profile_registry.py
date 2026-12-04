from tools.scalability_profiles import stage4_profile_registry
from tools.stage4_hybrid_benchmark import profile_fingerprint


def test_frozen_stage4_registry_has_unique_predeclared_split_profiles():
    first = stage4_profile_registry()
    second = stage4_profile_registry()

    assert set(first) == {'train', 'validation', 'development', 'final', 'control'}
    assert len(first['train']) == 8
    assert len(first['validation']) == 16
    assert len(first['final']) == 24
    assert len(first['control']) == 133
    assert [profile_fingerprint(item) for item in first['final'].values()] == [
        profile_fingerprint(item) for item in second['final'].values()]
    assert [profile_fingerprint(item) for item in first['control'].values()] == [
        profile_fingerprint(item) for item in second['control'].values()]

    all_names = [profile['name'] for split in first.values() for profile in split.values()]
    assert len(all_names) == len(set(all_names))
    assert all(profile['split'] == split for split, profiles in first.items()
               for profile in profiles.values())
    assert sum(profile.get('control_screening_required', False)
               for profile in first['validation'].values()) == 8