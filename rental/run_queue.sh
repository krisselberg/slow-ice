#!/bin/bash
# Runs the jobs listed in /root/ice/queue.txt one after another on this machine's card.
# Each line: <name> <nequil_steps> <nslide_steps> [key=value ...]   (see openmm_ice.py slide)
# Stops the rented machine 20 minutes after the last job, using the machine's own scoped key.
cd /root/ice || exit 1
date -u > STARTED
while read -r name neq nsl extra; do
  [ -z "$name" ] && continue
  python3 openmm_ice.py slide start.data CUDA mixed "$name" "$neq" "$nsl" $extra > "$name.out" 2>&1
  echo "exit=$? $(date -u)" > "DONE_$name"
  gzip -f -k -1 "$name/frames.lammpstrj"
  date -u > "ZIPPED_$name"
done < queue.txt
date -u > ALLDONE
sleep 1200
. /root/ice/selfstop.env
vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" > selfstop2.log 2>&1
