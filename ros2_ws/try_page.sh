for p in $(ps -eo pid,args | awk '/try_moves.py/ && !/awk/{print $1}'); do kill -9 $p; done
source ~/ros_env.sh; (setsid nohup python -W ignore ~/yam_ws/src/yam_moveit/scripts/try_moves.py > ~/yam_ws/try.log 2>&1 < /dev/null &); for k in $(seq 1 30); do [ "$(curl -s -m 2 -o /dev/null -w "%{http_code}" http://127.0.0.1:8094)" = 200 ] && break; sleep 1; done; echo page up
