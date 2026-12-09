## Game attempts (final model, only the cut sign)

| attempt | word | cut sign (frames at 30 fps) | median of the word | none | (a) orientation | (b) duration | (a)+(b) |
|---|---|---|---|---|---|---|---|
| `20261208_201048_0290_fail.npz` | 0290 السلام عليكم | 149 | 35 | rejected | accepted (mirrored) top-1 | rejected | accepted (mirrored) top-1 |
| `20261208_201112_0290_fail.npz` | 0290 السلام عليكم | 103 | 35 | rejected | accepted (mirrored) top-1 | rejected | accepted (mirrored) top-1 |
| `20261208_201124_0290_fail.npz` | 0290 السلام عليكم | 143 | 35 | rejected | accepted (mirrored) top-1 | rejected | accepted (mirrored) top-1 |
| `20261208_201152_0290_fail.npz` | 0290 السلام عليكم | 100 | 35 | rejected | accepted (mirrored) top-1 | rejected | accepted (mirrored) top-1 |
| `20261208_201204_0290_fail.npz` | 0290 السلام عليكم | 141 | 35 | rejected | accepted (mirrored) top-1 | rejected | accepted (mirrored) top-1 |
| `20261208_201215_0290_ok.npz` | 0290 السلام عليكم | 88 | 35 | accepted top-1 | accepted top-1 | accepted top-1 | accepted top-1 |
| `20261208_201243_0291_fail.npz` | 0291 تفضل | 89 | 29 | rejected | rejected | rejected | rejected |
| `20261208_201314_0290_ok.npz` | 0290 السلام عليكم | 133 | 35 | accepted top-1 | accepted top-1 | accepted top-1 | accepted top-1 |

**Attempts: correct acceptance / false acceptance (exact mean over the 150 wrong words)**

| group | n | none: correct / false | (a) orientation: correct / false | (b) duration: correct / false | (a)+(b): correct / false |
|---|---|---|---|---|---|
| all 8 attempts | 8 | 25.0% / 1.8% | 87.5% / 2.4% | 25.0% / 2.2% | 87.5% / 2.8% |

## Dataset (leave-one-signer-out, no flip, every test video of the held-out person)

**Correct acceptance / false acceptance (exact mean over the 150 wrong words)**

| group | n | none: correct / false | (a) orientation: correct / false | (b) duration: correct / false | (a)+(b): correct / false |
|---|---|---|---|---|---|
| held-out person 01 | 2501 | 89.6% / 1.4% | 90.4% / 2.5% | 90.0% / 1.5% | 90.8% / 2.7% |
| held-out person 02 | 2537 | 86.6% / 1.4% | 87.0% / 2.5% | 86.7% / 1.6% | 87.1% / 2.6% |
| held-out person 03 | 819 | 91.5% / 1.4% | 92.1% / 2.4% | 91.7% / 1.6% | 92.3% / 2.6% |
| all three | 5857 | 88.6% / 1.4% | 89.2% / 2.5% | 88.8% / 1.5% | 89.4% / 2.6% |

| group | none: top-1 / false (same world) / mirrored chosen | (a) orientation: top-1 / false (same world) / mirrored chosen | (b) duration: top-1 / false (same world) / mirrored chosen | (a)+(b): top-1 / false (same world) / mirrored chosen |
|---|---|---|---|---|
| held-out person 01 | 78.6% / 2.5% / 0.0% | 79.8% / 4.2% / 9.6% | 79.4% / 2.6% / 0.0% | 80.6% / 4.3% / 9.6% |
| held-out person 02 | 73.9% / 2.3% / 0.0% | 74.9% / 4.1% / 10.2% | 74.0% / 2.5% / 0.0% | 75.1% / 4.2% / 10.1% |
| held-out person 03 | 76.3% / 2.4% / 0.0% | 78.3% / 3.1% / 8.8% | 77.3% / 2.8% / 0.0% | 79.2% / 3.7% / 8.5% |
| all three | 76.3% / 2.4% / 0.0% | 77.5% / 4.0% / 9.8% | 76.8% / 2.6% / 0.0% | 78.1% / 4.2% / 9.7% |
