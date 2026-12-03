#!/bin/bash
# reset_timer.sh <seconds>: replace the hard time limit on a rented machine
pkill -f '^/bin/bash ./laststop.sh'; cd /root/ice
sed -i "s/^sleep .*/sleep $1/" laststop.sh; nohup setsid ./laststop.sh < /dev/null > /dev/null 2>&1 &
sleep 1; echo "timer pid $(pgrep -f '^/bin/bash ./laststop.sh' | head -1): $(grep ^sleep laststop.sh)"
