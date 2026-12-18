# Learning to close a silicon ring in seven simulated beam shots

Gabe Graves, Trained Matter · Microscopy Hackathon 3, challenge 3.18

All scenes show a simulation. The opening scenes are schematics. From 0:22.8 the film shows recorded commands and outcomes for demonstration trial 79, then results for 320 paired simulations. Motion between sites is illustrative. These local results are independent of competition scoring.

**0:00.4**  Hi, I'm Gabe Graves from Trained Matter. An electron beam can push a single silicon atom through graphene, one lattice site at a time. In this simulation, I get seven beam commands to fill six silicon sites.

**0:13.0**  Every command is a gamble. It can move the atom, miss, or damage the sheet. So a controller has to choose which atom to hit, in what order, and how hard.

**0:22.8**  Here is paired demo trial seventy-nine. My earlier policy, trained with PPO, shuttles one atom back and forth between the same two sites, and the ring never closes.

**0:33.1**  Same start, new learner. Afterstate fitted value iteration rematches the atoms to the open sites, and closes the ring in five commands.

**0:41.4**  How does it work? It learned from ten thousand, nine hundred and forty-six simulator steps. To score one move, it combines the simulator's probabilities for that move with a learned value for where the atoms end up.

**0:53.1**  Over three hundred and twenty paired trials, it closed two hundred and thirty-seven rings and damaged fifty-seven sheets. The gym's exposure learner closed two hundred and thirteen and damaged ninety-seven. The PPO policy closed one hundred and seventy-six.

**1:06.6**  A separate exact planner, with no learning, closed two hundred and forty. So the learner lands three rings short of exact planning.

**1:14.0**  The cost is exposure: it spends more beam per trial than PPO did. And the limits are real. This is a simulator, the learner uses its published probabilities, and these are development trials, not an official score.

**1:26.5**  Every recorded trial replays offline from fabrication.zip in the repository, so you can check each number yourself.
