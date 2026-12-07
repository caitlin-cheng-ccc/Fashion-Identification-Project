#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
# Use only where permitted by the image owner. Existing files are left intact.
if [ ! -s 'runway_001.jpg' ]; then
  curl --fail --location --silent --show-error 'https://media.nowfashion.com/Collections/New-York/2027-Ready-To-Wear-Spring-Summer-2027-New-York/Ashlyn/Ashlyn-Ready-To-Wear-Spring-Summer-2027-New-York-Runway-Look-026.JPG?class=large' -o 'runway_001.jpg.tmp'
  mv 'runway_001.jpg.tmp' 'runway_001.jpg'
fi
if [ ! -s 'runway_002.jpg' ]; then
  curl --fail --location --silent --show-error 'https://media.nowfashion.com/Collections/New-York/2026-Ready-To-Wear-Spring-Summer-New-York/COS/COS-Ready-To-Wear-Spring-Summer-2026-New-York-Fashion-Week-Runway-016.JPG?class=large' -o 'runway_002.jpg.tmp'
  mv 'runway_002.jpg.tmp' 'runway_002.jpg'
fi
if [ ! -s 'runway_003.jpg' ]; then
  curl --fail --location --silent --show-error 'https://media.nowfashion.com/Collections/New-York/2026-Ready-To-Wear-Spring-Summer-New-York/Off-White/Off-White-Ready-To-Wear-Spring-Summer-2026-New-York-Fashion-Week-Runway-017.JPG?class=large' -o 'runway_003.jpg.tmp'
  mv 'runway_003.jpg.tmp' 'runway_003.jpg'
fi
if [ ! -s 'runway_004.jpg' ]; then
  curl --fail --location --silent --show-error 'https://media.nowfashion.com/Collections/Paris/2027-Ready-To-Wear-Spring-Summer-2027-Paris/Louis%20Vuitton/Louis-Vuitton-Ready-To-Wear-Spring-Summer-2027-Paris-Runway-Look-010.JPG?class=large' -o 'runway_004.jpg.tmp'
  mv 'runway_004.jpg.tmp' 'runway_004.jpg'
fi
if [ ! -s 'runway_005.jpg' ]; then
  curl --fail --location --silent --show-error 'https://media.nowfashion.com/Collections/New-York/2027-Ready-To-Wear-Spring-Summer-2027-New-York/Magda%20Butrym/Magda-Butrym-Ready-To-Wear-Spring-Summer-2027-New-York-Runway-Look-029.JPG?class=large' -o 'runway_005.jpg.tmp'
  mv 'runway_005.jpg.tmp' 'runway_005.jpg'
fi
echo "Downloads finished. Verify image file types before using them."
