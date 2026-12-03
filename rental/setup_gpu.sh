#!/bin/bash
# One-time setup of a rented graphics-card machine: self-stop details, hard time limit, OpenMM.
# Usage: setup_gpu.sh <hard_limit_seconds>
mkdir -p /root/ice && cd /root/ice || exit 1
mv /root/openmm_ice.py /root/start.data /root/ice/ 2>/dev/null
tr "\0" "\n" < /proc/1/environ | grep -E "^CONTAINER_(ID|API_KEY)=" > selfstop.env
echo "selfstop lines: $(wc -l < selfstop.env)"
(command -v pip3 >/dev/null || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-pip >/dev/null 2>&1))
pip3 install -q "openmm[cuda12]" numpy vastai 2>&1 | grep -v WARNING | tail -2
cat > laststop.sh <<EOS
#!/bin/bash
sleep $1
. /root/ice/selfstop.env
vastai stop instance "\$CONTAINER_ID" --api-key "\$CONTAINER_API_KEY" > /root/ice/selfstop.log 2>&1
EOS
chmod +x laststop.sh; nohup setsid ./laststop.sh < /dev/null > /dev/null 2>&1 &
sleep 1; echo "timer pid: $(pgrep -f '^/bin/bash ./laststop.sh' | head -1)"; which vastai
nvidia-smi --query-gpu=index,name --format=csv,noheader; nproc
python3 -c "
import openmm as mm
print(mm.version.version, [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())])"
