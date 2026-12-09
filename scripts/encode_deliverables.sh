#!/bin/bash
# Deliverables from the ProRes picture master + final mix.
set -e
cd /content/apfy/out
M=master_prores_hq.mov; A=/content/apfy/mix_v1.wav
TAGS="-color_primaries bt709 -color_trc iec61966-2-1 -colorspace bt709 -color_range tv"
META=(-metadata "title=A Place for You" -metadata "comment=Finished 2160p24 master. Source 720p; 4K via hybrid upscale (Lanczos + temporally stabilised out-of-band ESRGAN detail).")
# 1. ProRes 422 HQ master with 24-bit PCM
ffmpeg -hide_banner -v error -y -i $M -i $A -map 0:v:0 -map 1:a:0 -c:v copy -c:a pcm_s24le $TAGS "${META[@]}" -movflags +write_colr APFY_master_prores422hq.mov
echo "prores done $(date +%T)"
# 2. 1080p preview (quick look / phones)
ffmpeg -hide_banner -v error -y -i $M -i $A -map 0:v:0 -map 1:a:0 \
  -vf "zscale=w=1920:h=1080:f=spline36:min=709:rin=limited:m=709:r=limited:d=error_diffusion,format=yuv420p" \
  -c:v libx264 -preset slow -crf 17 -tune grain -profile:v high -level 4.2 $TAGS \
  -x264-params "colorprim=bt709:transfer=iec61966-2-1:colormatrix=bt709" \
  -c:a aac -b:a 256k "${META[@]}" -movflags +faststart APFY_1080p_preview.mp4
echo "preview done $(date +%T)"
# 3. 4K H.264 High (8-bit, error-diffusion dithered) for maximum compatibility
ffmpeg -hide_banner -v error -y -i $M -i $A -map 0:v:0 -map 1:a:0 \
  -vf "zscale=f=spline36:min=709:rin=limited:m=709:r=limited:d=error_diffusion,format=yuv420p" \
  -c:v libx264 -preset slow -crf 14 -tune grain -profile:v high -level 5.2 $TAGS \
  -x264-params "colorprim=bt709:transfer=iec61966-2-1:colormatrix=bt709" \
  -c:a aac -b:a 320k "${META[@]}" -movflags +faststart APFY_2160p_h264.mp4
echo "h264 done $(date +%T)"
# 4. 4K HEVC Main10 (primary viewing master)
ffmpeg -hide_banner -v error -y -i $M -i $A -map 0:v:0 -map 1:a:0 \
  -vf "zscale=f=spline36:min=709:rin=limited:m=709:r=limited,format=yuv420p10le" \
  -c:v libx265 -preset slow -crf 13 -profile:v main10 -tag:v hvc1 $TAGS \
  -x265-params "aq-mode=3:psy-rd=2.0:psy-rdoq=3.0:rdoq-level=2:deblock=-2,-2:no-sao=1:no-strong-intra-smoothing=1:colorprim=bt709:transfer=iec61966-2-1:colormatrix=bt709:range=limited:log-level=error" \
  -c:a aac -b:a 320k "${META[@]}" -movflags +faststart APFY_2160p_hevc_main10.mp4
echo "hevc done $(date +%T)"
ls -la
echo ALL_DONE
