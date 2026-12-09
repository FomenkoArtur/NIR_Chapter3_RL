from tools.audit_b4_cross_tuning import audit as audit_historical_cross_tuning


def test_historical_cross_tuning_audit_reconstructs_used_profile_block():
    result = audit_historical_cross_tuning()
    assert result["profile_fingerprints_reconstructed_exactly"] is True
    failed = {f"{source}->{target}"
              for target, row in result["matrix"].items()
              for source, cell in row.items() if cell["status"] == "FAIL"}
    assert failed == {"D_oscillatory->A_lag", "B_delay->C_two_lag",
                      "B_delay->D_oscillatory", "C_two_lag->D_oscillatory"}