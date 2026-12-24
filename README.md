# A railway by simulated annealing

One file, `entry.py`, for the "beat the slime mould" challenge
(https://github.com/LordSecretive/beat-the-slime-mould).

```
python entry.py city.json network.json
```

It starts from the shortest tree that joins all the peaks and makes millions of small changes to it. The cost is the
length of track plus a price on people not reached, trips that wind and track whose loss strands a peak.

The code never sees the real railway, so it aims at fixed targets. I set those by looking at 41 real railways: the
kit's 5 and 36 more made with its `city.py`. No city data is stored here.

Needs Python 3.12, numpy, scipy and numba, in the versions the kit lists. Fixed seeds, counted steps, no stored
networks or places. Two processes, about 3 minutes a city on a 2-processor Linux machine.

It knows nothing about rivers, hills or cost, so it is not a plan for a real city.
