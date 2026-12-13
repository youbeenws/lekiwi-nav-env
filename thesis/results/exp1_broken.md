Broken episodes (no-detection success -> arm failure), classified from the no-detection trace after the arm's first failure decision:

| cond | arm | rescued | broken | false alarm | re-opened and re-grasped | caught without re-opening | other |
|---|---|---|---|---|---|---|---|
| C0 | gt | 16 | 11 | 0 (0%) | 9 (82%) | 2 (18%) | 0 |
| C0 | exec | 15 | 12 | 3 (25%) | 7 (58%) | 2 (17%) | 0 |
| C0 | vlm | 19 | 12 | 6 (50%) | 6 (50%) | 0 (0%) | 0 |
| C0 | fusion | 18 | 11 | 5 (45%) | 6 (55%) | 0 (0%) | 0 |
| C1 | gt | 18 | 10 | 0 (0%) | 9 (90%) | 1 (10%) | 0 |
| C1 | exec | 20 | 10 | 0 (0%) | 9 (90%) | 1 (10%) | 0 |
| C2 | gt | 9 | 1 | 0 (0%) | 1 (100%) | 0 (0%) | 0 |
| C2 | exec | 10 | 2 | 2 (100%) | 0 (0%) | 0 (0%) | 0 |
| C2 | vlm | 10 | 3 | 3 (100%) | 0 (0%) | 0 (0%) | 0 |
| C2 | fusion | 10 | 2 | 2 (100%) | 0 (0%) | 0 (0%) | 0 |
| C3 | gt | 30 | 6 | 0 (0%) | 5 (83%) | 1 (17%) | 0 |
| C3 | exec | 26 | 7 | 2 (29%) | 4 (57%) | 1 (14%) | 0 |

Steps by outcome (no-detection failures at the full budget 4200; detection-arm failure steps = time to notice the failure and end the episode):

| cond | arm | success: n, mean steps to success | failure: n, mean steps used | all: mean steps |
|---|---|---|---|---|
| C0 | none | 83, 495 | 117, 4200 (full budget) | 2662 |
| C0 | gt | 88, 517 | 112, 489 | 501 |
| C0 | exec | 86, 508 | 114, 548 | 531 |
| C0 | vlm | 90, 528 | 110, 520 | 523 |
| C0 | fusion | 90, 531 | 110, 504 | 516 |
| C1 | none | 86, 505 | 114, 4200 (full budget) | 2611 |
| C1 | gt | 94, 555 | 106, 525 | 539 |
| C1 | exec | 96, 556 | 104, 584 | 571 |
| C2 | none | 51, 420 | 149, 4200 (full budget) | 3236 |
| C2 | gt | 59, 496 | 141, 486 | 489 |
| C2 | exec | 59, 480 | 141, 537 | 520 |
| C2 | vlm | 58, 537 | 142, 519 | 524 |
| C2 | fusion | 59, 519 | 141, 493 | 501 |
| C3 | none | 62, 457 | 138, 4200 (full budget) | 3040 |
| C3 | gt | 86, 618 | 114, 583 | 598 |
| C3 | exec | 81, 582 | 119, 601 | 593 |
