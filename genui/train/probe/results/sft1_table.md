| | base (trigger) | base (official) | sft1-107 | sft1-214 | sft1-321 | sft1-428 |
|---|---|---|---|---|---|---|
| Probe UI Score (ui + text + followup) | 0.187 | 0.796 | 0.353 | 0.572 | 0.755 | 0.751 |
| UI Score, first-turn UI | 0.000 | 0.756 | 0.279 | 0.550 | 0.765 | 0.738 |
| Valid UI, first-turn UI | 0.000 (0/150) | 0.807 (121/150) | 0.307 (46/150) | 0.593 (89/150) | 0.807 (121/150) | 0.787 (118/150) |
| Valid UI, every item expecting UI | 0.044 (7/159) | 0.811 (129/159) | 0.333 (53/159) | 0.604 (96/159) | 0.805 (128/159) | 0.792 (126/159) |
| Decision UI / text / tool | 0.414 (87/210) | 0.881 (185/210) | 0.900 (189/210) | 0.924 (194/210) | 0.914 (192/210) | 0.933 (196/210) |
| Decision, expected text | 0.909 (30/33) | 0.970 (32/33) | 0.606 (20/33) | 0.636 (21/33) | 0.727 (24/33) | 0.788 (26/33) |
| Decision, expected tool | 0.833 (15/18) | 1.000 (18/18) | 1.000 (18/18) | 1.000 (18/18) | 0.944 (17/18) | 1.000 (18/18) |
| Hit max_tokens (trigger items) | 0 | 0 | 0 | 0 | 3 | 1 |
| Completion tokens, median | 458.5 | 936.5 | 911.5 | 1023.5 | 1017.5 | 999.5 |
| No trigger: reasons | 1.000 (30/30) | 1.000 (30/30) | 1.000 (30/30) | 1.000 (30/30) | 1.000 (30/30) | 1.000 (30/30) |
| No trigger: calls the tool when it should | 1.000 (10/10) | 1.000 (10/10) | 1.000 (10/10) | 1.000 (10/10) | 1.000 (10/10) | 1.000 (10/10) |
| No trigger: calls a tool when it should not | 0.000 (0/20) | 0.000 (0/20) | 0.000 (0/20) | 0.000 (0/20) | 0.000 (0/20) | 0.000 (0/20) |
| No trigger: OpenUI | 0.000 (0/30) | 0.000 (0/30) | 0.000 (0/30) | 0.000 (0/30) | 0.000 (0/30) | 0.000 (0/30) |
| No trigger: reasoning tokens, median | 278.5 | 278.5 | 204.0 | 244.0 | 272.0 | 194.0 |

Invalid first-turn and follow-up UIs by first failure:

| first failure | base (trigger) | base (official) | sft1-107 | sft1-214 | sft1-321 | sft1-428 |
|---|---|---|---|---|---|---|
| excess-args | 0 | 0 | 7 | 11 | 6 | 6 |
| fatal | 33 | 0 | 0 | 0 | 0 | 0 |
| missing-required | 0 | 0 | 0 | 0 | 1 | 0 |
| no-root | 1 | 0 | 0 | 0 | 0 | 0 |
| type-mismatch | 0 | 0 | 52 | 27 | 9 | 13 |
| unknown-component | 1 | 0 | 38 | 19 | 6 | 6 |
| unresolved-reference | 0 | 6 | 1 | 2 | 1 | 1 |

Valid first-turn UIs by family (valid / items):

| family | base (trigger) | base (official) | sft1-107 | sft1-214 | sft1-321 | sft1-428 |
|---|---|---|---|---|---|---|
| calendar_agenda | 0/7 | 7/7 | 4/7 | 4/7 | 4/7 | 5/7 |
| comparison | 0/7 | 4/7 | 2/7 | 5/7 | 6/7 | 6/7 |
| concept_explainer | 0/7 | 2/7 | 0/7 | 0/7 | 4/7 | 5/7 |
| currency_crypto | 0/7 | 6/7 | 2/7 | 7/7 | 7/7 | 7/7 |
| database_query | 0/6 | 6/6 | 2/6 | 4/6 | 6/6 | 4/6 |
| expense_tracker | 0/7 | 7/7 | 4/7 | 5/7 | 7/7 | 6/7 |
| fitness_health | 0/7 | 7/7 | 2/7 | 5/7 | 5/7 | 6/7 |
| flight_search | 0/7 | 6/7 | 0/7 | 3/7 | 7/7 | 5/7 |
| hotel_search | 0/7 | 7/7 | 0/7 | 4/7 | 6/7 | 7/7 |
| how_to_guide | 0/7 | 1/7 | 1/7 | 2/7 | 5/7 | 4/7 |
| inbox_messages | 0/7 | 7/7 | 7/7 | 4/7 | 5/7 | 6/7 |
| info_collection_form | 0/7 | 5/7 | 0/7 | 2/7 | 2/7 | 3/7 |
| local_places | 0/7 | 6/7 | 0/7 | 5/7 | 6/7 | 5/7 |
| news_feed | 0/6 | 6/6 | 1/6 | 2/6 | 4/6 | 5/6 |
| planning_calculator | 0/6 | 5/6 | 1/6 | 6/6 | 5/6 | 4/6 |
| product_search | 0/6 | 6/6 | 2/6 | 1/6 | 4/6 | 4/6 |
| project_tasks | 0/6 | 5/6 | 2/6 | 5/6 | 5/6 | 6/6 |
| stock_market | 0/6 | 4/6 | 3/6 | 5/6 | 5/6 | 6/6 |
| text_summary | 0/6 | 4/6 | 3/6 | 4/6 | 6/6 | 5/6 |
| travel_itinerary | 0/6 | 6/6 | 1/6 | 5/6 | 4/6 | 3/6 |
| user_data_viz | 0/6 | 6/6 | 4/6 | 3/6 | 6/6 | 6/6 |
| weather_forecast | 0/6 | 5/6 | 2/6 | 4/6 | 6/6 | 4/6 |
| web_search | 0/6 | 3/6 | 3/6 | 4/6 | 6/6 | 6/6 |
