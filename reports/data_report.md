# Full Data Preparation Report

- Dataset: `lmsys/lmsys-chat-1m`
- Revision: `200748d9d3cddcc9d782887541057aca0b18c5da`
- Source rows scanned: **1,000,000**
- Processed examples: **1,480,803**

## Splits

split
train         1059139
test           213156
validation     208508

## Classes

length_class
0    1071816
1     402372
2       6615

## Languages

language
English    1480803

## Target tokens

count    1.480803e+06
mean     1.902245e+02
std      1.753583e+03
min      1.000000e+00
25%      4.500000e+01
50%      1.280000e+02
75%      2.730000e+02
max      7.384470e+05

## Truncation

input_truncated
False    1122165
True      358638

## Exclusions

{
  "no_valid_user_assistant_pair": 1457
}

## Acceptance checks

- Unique sample IDs: `True`
- Group leakage: `True`
- Finite numeric features: `True`
- Model text <= 512 cl100k_base tokens: `True` (maximum observed: 510)
