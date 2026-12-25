#!/usr/bin/env bash
# The paid afternoon, step by step. Finished steps are skipped, so it can be restarted at any time.
#   cloud/run.sh check | stills | collect-small | train | photos | videos-small   short version for a small budget
#   cloud/run.sh check | collect | train | drive | videos                full version with scored drives
set -euo pipefail
cd "$(dirname "$0")/.."
export ADPIPE_PROFILE=carla
py=.venv/bin/python
case "${1:?step}" in
check)   $py -m adpipe.carla_sim.check ;;
collect) $py -m adpipe.carla_sim.collect --frames 120 --cars 4 ;;
stills)  $py -m adpipe.carla_sim.stills ;;
collect-small)  # Town02 picks the best checkpoint, Town04 (motorway) and Town05 (city) are the unseen test towns
         $py -m adpipe.carla_sim.collect --frames 300 --cars 6 --towns Town10HD_Opt Town03_Opt Town06_Opt Town01_Opt \
           --weather rain_dusk rain_day sunset
         $py -m adpipe.carla_sim.collect --frames 120 --cars 6 --towns Town02_Opt Town07_Opt --weather rain_dusk rain_day sunset
         $py -m adpipe.carla_sim.collect --frames 120 --cars 6 --towns Town05_Opt Town04_Opt --weather rain_dusk sunset
         $py -m adpipe.carla_sim.collect --frames 102 --cars 6 --weather noon afternoon overcast wet_night fog ;;
train)   # Fine-tunes the MetaDrive network if it is there, otherwise starts from ImageNet weights.
         if [ -f runs/seg/best.pt ]; then $py -m adpipe.perception.train --init runs/seg/best.pt --epochs 15 --lr 5e-4
         else $py -m adpipe.perception.train --epochs 15; fi
         $py -m adpipe.perception.export
         $py -m adpipe.perception.calibrate
         $py -m adpipe.carla_sim.image_check ;;
photos)  for t in Town10HD_Opt Town03_Opt Town06_Opt Town04_Opt Town01_Opt Town07_Opt; do
           $py -m adpipe.carla_sim.stills --town $t --seed 0 1 2 \
             --weather noon afternoon overcast sunset rain_day rain_dusk wet_night fog
         done ;;
drive)   # scored drives on towns the network has never seen, all in one table
         for w in noon rain_day rain_dusk; do
           $py -m adpipe.carla_sim.drive --town Town05_Opt --weather $w --seed 0 1 2 3 --out runs/carla_drives.jsonl
           $py -m adpipe.carla_sim.drive --town Town04_Opt --style straight --length 600 --weather $w --seed 0 1 2 3 \
             --out runs/carla_drives.jsonl
         done ;;
videos-small)
         for s in ${SEEDS:-0 1 2}; do
           $py -m adpipe.carla_sim.drive --town Town10HD_Opt --weather rain_dusk --seed $s --length 250 \
             --video runs/carla_video --out runs/carla_drives.jsonl
         done ;;
videos)  $py -m adpipe.carla_sim.drive --town Town10HD_Opt --weather rain_dusk --seed ${SEED:-0} --video runs/carla_video
         $py -m adpipe.carla_sim.drive --town Town10HD_Opt --weather rain_dusk --seed ${SEED:-0} --fault camera_glare \
           --video runs/carla_video
         $py -m adpipe.carla_sim.drive --town Town04_Opt --style straight --length 600 --weather sunset \
           --seed ${SEED:-0} --video runs/carla_video ;;
*) echo "unknown step $1"; exit 2 ;;
esac
