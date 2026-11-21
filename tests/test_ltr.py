def test_lightgbm_available():
    import lightgbm as lgb
    assert lgb.__version__ == '4.7.0'
