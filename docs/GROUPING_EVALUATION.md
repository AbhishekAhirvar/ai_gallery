# Grouping evaluation

Automatically mixing two people into one album can send the wrong photos to someone. VowScan sends a proposed album to review if two of its detections come from the same photo. A person can appear more than once in a mirror shot or a collage, so the app keeps every face available for manual assignment.

## Repeat the group photo check

After installing the project dependencies, run from the repository root:

```sh
python -m benchmarks.check_group_photo
```

This uses the generated four-person cover photo and the same preprocessing, detector and clusterer as the app. InsightFace downloads the model on first launch if the local model cache is empty.

| Run on the same input | Detections | Automatic albums | Detections kept for review |
| --- | ---: | ---: | ---: |
| Before the co-occurrence check | 4 | 2 | 0 |
| With the co-occurrence check | 4 | 0 | 4 |

That verifies one failure case. It does not measure recognition accuracy on wedding albums. The offline tests also check that a valid proposal from distinct photos stays grouped while a conflicting proposal goes to review.

## Measure an album you have permission to use

Label each face in a small sample by person, using separate photos in different lighting and at different angles. Compare the labels with automatic album assignments and report:

- **Pairwise precision.** Of the face pairs assigned to the same album, how many share a person label?
- **Pairwise recall.** Of the face pairs sharing a person label, how many land in the same automatic album?
- **Review rate.** Of the detected faces, how many are left for manual assignment?

Record how many labeled faces were detected. Track missed detections separately from clustering results. Use a fixed reference sample when changing thresholds so you can see the effect on all three measures.
