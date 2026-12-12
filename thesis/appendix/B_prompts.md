# 부록 B. VLM 프롬프트 전문 (v12, 고정본)

카메라 지정(keys.json): `{"j1": ["wrist"], "jd": ["wrist"], "j3": ["wrist", "base"], "j4": ["wrist"]}`

## J1

```
You are checking a mobile robot arm that just tried to pick up a small white bottle from the floor.
The image is from a camera on the robot's wrist that looks along the gripper: the two grey gripper fingers are always visible at the bottom of the image. If the gripper is holding the bottle, the white bottle is seen between the fingers, very close to the camera, and covers a large part of the image. If the gripper is empty, there is nothing between the fingers and the rest of the image is plain grey floor.
Question: is the bottle now held between the gripper fingers?
Answer with exactly one word: HELD or NOT_HELD.

```

## JD

```
You are monitoring a mobile robot arm that grasped a small white bottle and is lifting it.
The image is from a camera on the robot's wrist that looks along the gripper: the two grey gripper fingers are always visible at the bottom of the image. If the gripper is holding the bottle, the white bottle is seen between the fingers, very close to the camera, and covers a large part of the image. If the gripper is empty, there is nothing between the fingers and the rest of the image is plain grey floor.
Question: is the bottle still held between the gripper fingers?
Answer with exactly one word: HELD or DROPPED.

```

## J3

```
A mobile robot arm failed to pick up or dropped a small white bottle.
Image 1 is from the camera on the robot's wrist, image 2 from the camera on the front of the robot base.
Question: is the bottle standing upright on its base, or lying on its side (toppled)?
Answer with exactly one word: STANDING, TOPPLED, or UNKNOWN (only if the bottle cannot be seen in either image).

```

## J4

```
The image is from a camera on a robot's wrist; the two grey gripper fingers are always visible at the bottom of the image.
Look only at the area directly above and between the two fingers.
Is the top of a white bottle (a round white cap) visible there, standing on the grey floor?
Answer PLACED if a white bottle cap is clearly visible right there, or NOT_PLACED if that area shows only floor, a plain wall, or no bottle.
Answer with exactly one word: PLACED or NOT_PLACED.

```
