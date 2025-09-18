## Installation
This code is compatible with the training schemes in https://github.com/hmorimitsu/ptlflow. The exact versions of the packages we used for our tests are listed in [requirements.txt](requirements.txt).

We train our model in four stages as follows.
## Training
### Stage 1: FlyingChairs

```bash
python train.py --config ptlflow/models/BHSFlow/configs/BHSFlow-train1-chairs.yaml
```

### Stage 2: FlyingThings3D

```bash
python train.py --config ptlflow/models/BHSFlow/configs/BHSFlow-train2-things.yaml
```

### Stage 3: FlyingThings3D+Sintel+KITTI+HD1K
```bash
python train.py --config ptlflow/models/BHSFlow/configs/BHSFlow-train3-sintel.yaml
```

### Stage 4: KITTI 2015
```bash
python train.py --config ptlflow/models/BHSFlow/configs/BHSFlow-train4-kitti.yaml
```

## Validation

Checkpoints are availble at [checkpoints](checkpoints). To validate our model on the training sets of Sintel and KITTI, use the following command at the root folder of PTLFlow:

```bash
python validate.py --config ptlflow/models/BHSFlow/configs/BHSFlow-validate-things.yaml
```

## Test

The results submitted to the public benchmarks are generated with the respective commands below.

### MPI-Sintel

```bash
python test.py --config ptlflow/models/BHSFlow/configs/BHSFlow-test-sintel.yaml
```

### KITTI 2015

```bash
python test.py --config ptlflow/models/BHSFlow/configs/BHSFlow-test-kitti.yaml
```