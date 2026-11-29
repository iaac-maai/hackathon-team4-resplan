# Wednesday: user stories and diagrams

These are the diagrams we drew on Wednesday 18 November in Miro, **before** we built the app, exported as they were (4 pages). They show what we planned, not what we built. The diagrams of the final app are in [`../../04_final/diagrams/`](../../04_final/diagrams/), and the differences are listed in [`../README.md`](../README.md#wednesday-diagrams-against-the-app-we-built).

## User stories

**Story 1: get options.** As an architect at the start of a design, I want to photograph the outline of a flat and give its area, the number of bedrooms and balcony yes/no, so that I get 5 different floor plans that fit the outline, with the rooms sized and connected the way they usually are in real apartments, ranked by a score, and can continue the best one in CAD (DXF).

**Story 2: compare and choose later.** As an architect, I want to come back to my earlier requests and compare their options side by side by score (room sizes, door connections, windows, rectangular rooms), so that I can choose the one to develop further, even after a reload and even when the model is asleep.

## System diagram

The numbers on each line are the steps of the sequence diagrams below: 5–6 log in, 10–28 story 1 (through Render), 30–40 story 2 (only D1 and R2, no model needed).

![Wednesday: user stories and system diagram](1_user_stories_and_system.png)

## Sequence diagrams

Each column is one part of the system diagram, time goes down. A full arrow is a request, a dashed arrow the answer, a grey box happens only sometimes.

**Sequence 1: log in (steps 1–9)**

![Wednesday: sequence 1, log in](2_sequence_login.png)

**Sequence 2: get 5 options (story 1, steps 10–28).** The model on Render sleeps after 15 minutes: the Worker first asks `/health`, and if it gets no answer the page shows a calm message and tries again.

![Wednesday: sequence 2, get 5 options](3_sequence_get_options.png)

**Sequence 3: compare later (story 2, steps 29–40).** Render is not in this diagram: comparing works even when the model sleeps.

![Wednesday: sequence 3, compare later](4_sequence_compare_later.png)
