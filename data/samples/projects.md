# Nimbus Labs — Projects

Project Atlas is the flagship product of Nimbus Labs: a flood-forecasting platform that predicts river and coastal flooding up to seventy-two hours ahead. Project Atlas was built by the Orion Team. Its forecasts combine rainfall radar, river gauge readings and tide data, and they are delivered to emergency services through a web dashboard and an alerting API.

Under the hood, Project Atlas depends on Kestrel, a time-series database designed for very high write volumes from environmental sensors. Kestrel stores every sensor reading that Project Atlas uses for training and for live forecasts. Without Kestrel, Atlas would not be able to keep up with the tens of thousands of readings it receives each minute.

Kestrel was developed in-house by the Helix Team in 2020, after off-the-shelf databases proved too expensive at the scale Nimbus Labs needed. Kestrel is written in Rust and is now also used by other internal services, although Project Atlas remains its largest consumer. The Helix Team released a stripped-down version of Kestrel as open source in 2023.

The first public pilot of Project Atlas ran with the Rhine Delta Water Board, a regional water authority in the Netherlands. During the pilot, Atlas forecasts were compared against the water board's own models for one full winter season. The pilot was judged a success and became a multi-year contract in 2023.

Project Beacon is a newer product: a wildfire early-warning system that uses satellite imagery and weather data. Project Beacon was created by the Lumen Team together with the Sierra Forest Agency, a public forestry agency in northern Spain. Beacon is still in beta and is not yet sold to other customers.

Both products share a design system and a common alerting service so that customers using Atlas and Beacon receive warnings in a consistent format.
