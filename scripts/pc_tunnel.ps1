# Run on the operator PC. This process only holds an SSH socket.
# It does not write images, states, or episodes.
# Server localhost:18112 is forwarded to the AGX robot server.
ssh -p 60022 -N -o ExitOnForwardFailure=yes -R 127.0.0.1:18112:192.168.1.240:18112 sdg@180.201.174.219
