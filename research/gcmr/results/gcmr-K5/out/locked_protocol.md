# GCMR K5 locked protocol (written before target labels are read)

- dataset: **wilds_civilcomments_v1.0** (K0 preference order ['wilds_civilcomments_v1.0', 'uci_gas_sensor_drift']; skipped: none)
- encoders: {"A": "HashingVectorizer(word 1-2-grams, 2^20, no sign) + LogisticRegression(max_iter=1000)", "B": "HashingVectorizer(char_wb 3-5-grams, 2^20, no sign) + LogisticRegression(max_iter=1000)", "anchor": "LogisticRegression(max_iter=1000) on [A|B] features", "n_features": 1048576}
- source fit / cal rows: 134519 / 134519; target rows 133782
- frozen bin edges (source fit): A=[0.04017, 0.066143, 0.123572] B=[0.029644, 0.056315, 0.120724]
- budget d (source domains, excess drift beyond Hoeffding noise): **0.355428**
- leave-one-domain-out audit supports Assumption A: **False**
- source domains: male n=14917 excess=0.1274100144652611; female n=18169 excess=0.10324281781334897; LGBTQ n=4241 excess=0.281279824127299; christian n=13422 excess=0.08810245228483068; muslim n=6974 excess=0.3072947470611203; other_religions n=3332 excess=0.11803497414104007; black n=4973 excess=0.3554284208411196; white n=8323 excess=0.35438323750731543; none n=80401 excess=0.08349079262545205
- target environments: {'test_no_identity': 81235, 'test_gender_identity': 28193, 'test_religion_race_identity': 30732}
- seeds [4500, 4501, 4502, 4503, 4504]; min(12000, floor(0.8 |env|)) without replacement
- methods: GCMR_graph (primary), fixed/random/max-cert, all-moments, one-view, prior-only, max-entropy, naive Bayes; protocol gcmr-real-v1
- lock sha256: c3c152714088e48b693ccd9a3ea2b238876cb8e6fd4bd2199e5d1b3cb9fce808
