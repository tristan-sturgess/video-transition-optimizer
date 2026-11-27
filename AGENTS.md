# AGENTS.md

Guidance for coding agents working in this repository.

## Start here

- [README.md](README.md): what the project is, and what the sample recordings are.
- [docs/roadmap.md](docs/roadmap.md): what to build now, what is deferred, and how to test it.
- [docs/architecture.md](docs/architecture.md): roles, planned tools, fixed rules, open decisions.
- [docs/transcription.md](docs/transcription.md): which transcription measurements matter, and the published results behind the model choice.
- [docs/cut-optimization.md](docs/cut-optimization.md): how a cut is refined and scored. Most of it describes later work; the doc says which parts Milestone 1 uses.
- [scripts/README.md](scripts/README.md): what each fixture script does.
- [.agents/skills/add-fixture/SKILL.md](.agents/skills/add-fixture/SKILL.md): how to add a recording or a clip to the fixture set. Follow it when doing that work.
- [.agents/skills/review-cut/SKILL.md](.agents/skills/review-cut/SKILL.md): how to generate the HTML review of one scored cut. Follow it when doing that work.

## How to work on this project

The goal is a working proof of concept as fast as possible.

- **Build the simplest thing that works.** Get one cut on one sample working end to end before making anything general.
- **Delay decisions until they have to be made.** Many questions in the docs are open on purpose. If the task in front of you does not need an answer, leave the question open. If it does, pick the simplest option that works for the sample recordings and record it in the [open decisions table](docs/architecture.md#open-decisions).
- **Do not build ahead of the current milestone.** The docs describe later ideas so they are not lost. They are not a to-do list.
- **Add a dependency only when a task needs it.** The libraries named in the docs are candidates, not requirements.
- **Measure before optimizing.** Do not speed something up until it is measurably slow.
- **Write Python, managed with `uv`.** Prefer small pure functions for feature calculation and ranking, with a thin CLI on top. The tools keep no state between calls.
- **Keep the docs current.** When a decision is made or a plan changes, update the doc in the same change.

## Rules that are already decided

These hold from the first line of code. The reasoning is in [docs/architecture.md](docs/architecture.md#fixed-rules).

- Never modify, move, or delete source media, including everything under `samples/`. Write outputs somewhere else.
- The tools never decide whether an edit happens. No accept/reject thresholds. A poor-scoring cut is still returned if it is technically feasible.
- Never invent a measurement. If something could not be measured, say so in the output.
- Do not commit sample media or rendered output to git.

## Platforms

The tools must run on both Windows and macOS.

- Build paths with `pathlib`, and pass commands to FFmpeg as argument lists, not shell strings. Shell quoting differs between the two systems.
- Do not require an NVIDIA GPU. Anything that uses a model, such as transcription, has to work on a Mac too. Slower there is fine.
- Do not hard-code where a tool is installed, and do not assume anything about the machine beyond what setup provides.

## Setup

Getting from a fresh clone to working tools should take as little effort as possible on either system.

- **Every dependency needs a low-friction way to install it.** That includes Python packages, system tools such as FFmpeg, and model downloads. Prefer a setup script or a single command. Where a step cannot be automated, write the exact instructions in the README.
- **Add the setup step in the same change as the dependency.** A dependency that only works because it happened to be installed already is a bug.
- **Write and test setup only for the system you are working on.** Do not write setup for the other system without being able to run it. Say in the README which system is covered and which is still to do, so the gap is visible.
- **Setup should be safe to run again**, and should say clearly what is missing when it cannot fix something itself.

## Working with the samples

- `fixtures/` is the committed subset: full raw tracks as FLAC, their transcripts, and short video clips. `samples/` is the full local archive. `scripts/` builds and checks `fixtures/`. Its outputs stay in `out/`.
- File and folder names contain spaces and apostrophes. Quote every path.
- All samples share one format (1080p, constant 24 fps, 44.1 kHz mono). Code may assume this for now, but it must check the assumption with `ffprobe` and fail with a clear error rather than produce wrong timestamps on a file that differs.
