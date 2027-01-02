# Grappling CV

**Two tangled bodies, and a model that reads who controls the position.**

Computer vision for Brazilian Jiu-Jitsu. It reads the skeletons of both athletes and names the position: 18 classes, from standing to back control, including who is on top.

![Three grappling scenes. In the original data only one athlete has a skeleton. After SAM 2.1 and PMPose, both do](assets/skeletons.png)

## Jiu-jitsu breaks pose estimators

Limbs cross, one athlete covers the other, and the one at the bottom disappears. In the original skeletons, almost 1 in 5 athletes was simply not there.

So I went looking for them. SAM 2.1 cuts each athlete out of the photo and PMPose draws the skeleton that was missing.

| | Original skeletons | Filled skeletons |
|---|---|---|
| Athletes without a skeleton | 18.3% | **2.6%** |
| Macro F1, all photos | 0.58 | **0.62** |
| Macro F1, photos where a skeleton was missing | 0.43 | **0.53** |

Same classifier, same split, 24,073 photos. The score improved in all 5 folds, although the confidence intervals still overlap. Each fold holds out whole blocks of time, with a 12 second gap, so the model is never tested on a near copy of a photo it trained on.

## Where it still fails

![Three mistakes: a takedown read as turtle, a mount read as side control, and standing back control read as a takedown](assets/mistakes.png)

Half guard and takedowns are the hardest. A takedown is a movement, and this model sees one frozen photo at a time.

## Next steps

1. **Use movement.** A model that reads about 3 seconds of movement. In progress.
2. **Try new video.** Test it on my own footage.
3. **Keep score.** Turn positions into IBJJF points. This is the goal, and it does not exist yet.

## Run it

Download the images and annotations from [ViCoS](https://vicos.si/resources/jiujitsu/) into `ViCoS/images/` and `ViCoS/annotations.json`, then run `notebooks/main.ipynb` from top to bottom. It needs an NVIDIA GPU: on an RTX 5060 Laptop (8 GB) each photo takes about 0.34 seconds.

| Folder | What is inside |
|---|---|
| `notebooks/` | `main` (skeletons, training, results), `baseline` and `vicos_eda` |
| `models/` | SAM 2.1 and PMPose |
| `src/` | Features, split, classifiers and evaluation |
| `experiments/` | The blind comparison between pose methods |

## Credits

Built on the [Brazilian Jiu-Jitsu Positions Dataset](https://vicos.si/resources/jiujitsu/) and the paper *Video-Based Detection of Combat Positions and Automatic Scoring in Jiu-jitsu* by Valter Hudovernik and Danijel Skočaj (MMSports 2022).

The code is MIT. The two images on this page are not: they are ViCoS photos that I cropped and drew skeletons on, shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The dataset is not in this repository.
