# Seven shots to build a silicon ring

Gabe Graves · AtomFab Gym · Microscopy Hackathon 3.18

[Film](demo_318_atomfab.mp4) · [English captions](demo_318_atomfab.vtt) · [Simulation records](fabrication.zip) · [Training details](TRAINING.md)

Open `report.html` from the extracted archive. At episode 10 switch between `policy` and `joint_dp`. The model records the silicon sites after each shot. The animation illustrates how they change. The white outline follows the atom that starts at site 24. Exposure units and damage events come from the simulator.

The film follows the network through a successful recovery. Figure 1 of the [paper](SUMMARY.pdf) follows a failure in episode 79. The table at 1:29 covers all 128 paired trials in the first draw, including both examples. These trials were used during development.

GPT-6.3 Astra wrote the narration and Chatterbox generated the voice. Gregory Lorenz supplied the simulator, starter agents and viewer. See the [methods and credits](METHODS.md).

## Narration

**00:00:00.500 – 00:00:08.133**

Watch this silicon atom. I'm aiming the electron beam at the carbon next to it, hoping they'll trade places.

**00:00:08.533 – 00:00:14.733**

There it goes, the wrong way. Now it takes two moves just to get that atom into the ring.

**00:00:15.333 – 00:00:24.567**

I gave my controller seven shots to put six silicon atoms in a ring. Here in the simulation, it uses every last shot.

**00:00:25.067 – 00:00:35.833**

I trained a neural network to pick the atom, where to aim, and how much exposure to use. It earns a reward for finishing, and pays a penalty for damage.

**00:00:36.433 – 00:00:43.600**

Look at what it does after that first slip. It leaves our atom alone, and moves the other four into place.

**00:00:44.100 – 00:00:50.600**

That leaves two shots. One to get back to where we started, and one to close the ring.

**00:00:52.000 – 00:00:59.400**

Let me rewind to that same slip. This time I'll use a planner that knows the odds of each outcome.

**00:00:59.900 – 00:01:07.867**

It works backwards from the last shot, weighing the chance of finishing against the risk of damage and the cost of each move.

**00:01:08.400 – 00:01:17.300**

It turns the atom right around, and raises the exposure. That makes a swap more likely, but it also makes damage more likely.

**00:01:17.867 – 00:01:24.567**

With one shot left, there's just one gap. And this time, the beam damages the sheet.

**00:01:25.867 – 00:01:36.467**

If you only saw this run, you'd pick the network. Across a hundred and twenty eight paired trials, it finished seventy rings. The planner finished ninety six.

**00:01:37.067 – 00:01:44.733**

Even the starter agent that learned just the exposure finished more rings than my network, though it damaged more sheets.

**00:01:46.133 – 00:01:56.733**

You can replay trial ten in the offline viewer. These odds come from a simulator. We'd need measurements before choosing beam settings on a microscope.
