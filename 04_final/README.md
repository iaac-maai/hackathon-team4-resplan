# 04 · Final hand-in: Sketcheat

Team 4: Daria Basha, Fawad Saleem, Hetashri Kalyani, Luis Wulf. AI Methods I, hackathon, IAAC MaAI, 16 to 20 November 2026.

![The app in five steps](../docs/images/app_tour.gif)

## Use case

An architect at the start of a design has the outline of a flat and a brief. They draw the outline on paper, take a photo, and type the area, the number of bedrooms and balcony yes or no. Sketcheat answers with five different floor plans that fit the outline, with rooms, walls, doors and windows in metres, ranked by a score. They save the ones they like to their gallery, adjust them, and download each as a DXF to continue in CAD. The plans are a starting point for the architect, not a checked design.

## Live links

| Part | Link |
|---|---|
| App | https://sketcheat-team4.pages.dev |
| Layout server, our model (Render) | https://team4-layout-server.onrender.com · [`/health`](https://team4-layout-server.onrender.com/health) |
| Search server (Render) | https://team4-resplan-server.onrender.com |
| Model | the layout model v2 is on [Hugging Face](https://huggingface.co/iaac-maai/hackathon-team4-layout-cvae) (ONNX); the layout server downloads it when it starts; Monday's CVAE is on [Hugging Face](https://huggingface.co/iaac-maai/hackathon-team4-resplan-ae) |
| Privacy page | https://sketcheat-team4.pages.dev/privacy |

**How a visitor gets in:** create an account with an email and a password, or log in. Supabase Auth keeps the accounts; the Pages middleware checks the session on every request and gives the user id to the API, so each user sees only their own designs. A test account is in the course hand-in, never in this repository.

## Diagrams

- [System](diagrams/1_system.md): every box and arrow mapped to the code
- [User flow](diagrams/2_user_flow.md)
- [Sequence: log in, generate, save](diagrams/3_sequence.md)
- Wednesday, before building: [user stories, system and sequence diagrams](../03_app/diagrams/), and how the built app differs from them in [`03_app/README.md`](../03_app/README.md#wednesday-diagrams-against-the-app-we-built)
- [Proofs](PROOFS.md): database, protected API, connection to Render, no secrets, own data only

## Our three statements

### What is clear

The model on its own is not enough. It learned where living rooms, bedrooms and bathrooms usually go inside an outline, but only about one picture in five passes our rules for a real plan. That is why we let it draw 30 pictures per request and keep the best five. On 300 test outlines it had never seen, 91% of the requests got five options. The model gives us variety, the rules make the plans usable, and we only saw how well it works when we tested both together, the way the app runs them.

### What is still unclear

We don't know yet if the options are good architecture. Our score sorts the five options of one request, but almost every best option lands between 0.85 and 0.96, so it can't really tell a good plan from an okay one, and no architect has checked it against their own judgement. We also tested on outlines traced from ResPlan, not on photos of real hand sketches. Flats with four or more bedrooms still fail too often, because there are few of them in the training data. And the free server works for one or two users at a time: when we sent ten requests at once, it ran out of memory.

### What we would do next

Show the options to architects: give them real sketches, let them rate the five plans, and see if they agree with our score. Use those ratings and more large flats to train the model further, so fewer pictures get thrown away. Put the v2 training log next to the model on Hugging Face, so anyone can repeat the training, not only our test. And let people draw the outline directly in the app, next to the photo, so the outline is always clean.

## Limitations

- **Quality is not checked by people.** The score is our ranking (room sizes, doors, windows, rectangular rooms), not a check against building codes, accessibility or comfort.
- **Large flats.** With 4 bedrooms 75% of test requests get five options, with 5 bedrooms one of three; the model merges bedrooms that lie side by side ([test](../01_autoencoder/notebook/09_test_outlines.ipynb)).
- **Most pictures are dropped:** 21% pass the rules, and 26% of requests need a second round of 30 pictures, which makes them slower.
- **Hand sketches:** the photo step needs a closed outline drawn clearly on paper; otherwise the user taps the corners.
- **Free servers:** Render sleeps after 15 minutes, so the first request takes about a minute; one request at a time, others wait in line or get "busy".
- **The v2 training curve** is not in the repository (see [`01_autoencoder/`](../01_autoencoder/README.md#which-notebook-makes-which-model)).
- **Data:** ResPlan flats come from real-estate listings; other building cultures and very unusual outlines are not covered.
