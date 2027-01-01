#!/usr/bin/env python3
"""Audio instrument classifier — MFCC/CNN pipeline structure, demo mode.

Background: based on the author's college project "Indian Musical
Instruments Recognition" (Python / TensorFlow / MFCC / CNN), which reported
96% accuracy on its college dataset. That figure is the college project's
reported result — it is NOT re-measured here and no dataset is bundled.

This repo makes the pipeline runnable anywhere: synthetic tones stand in for
instrument recordings, spectral (MFCC-style mel-band) features are extracted
with the standard library only, and a nearest-centroid classifier is trained
and evaluated. Swap in real recordings + the CNN in cnn_model.py for the
full version.
"""
import argparse, json, math, random, sys
from collections import defaultdict

CLASSES={"veena_like":(220,440,660),"flute_like":(523,1046,1568),
         "tabla_like":(150,300,900),"harmonium_like":(349,698,1046)}
SR=8000; N=2048
MEL_BANDS=[100,200,300,450,650,900,1250,1700,2300,3000]

def synth(freqs, seed):
    rng=random.Random(seed); phase=[rng.uniform(0,6.28) for _ in freqs]
    jitter=[1+rng.uniform(-0.01,0.01) for _ in freqs]
    return [sum(math.sin(2*math.pi*f*j*i/SR+ph)/(k+1)
            for k,(f,j,ph) in enumerate(zip(freqs,jitter,phase)))
            + rng.uniform(-0.03,0.03) for i in range(N)]

def mel_features(signal):
    """MFCC-style features: Goertzel energy per mel-ish band, log-scaled."""
    feats=[]
    for f in MEL_BANDS:
        w=2*math.pi*f/SR; coeff=2*math.cos(w); s1=s2=0.0
        for x in signal:
            s0=x+coeff*s1-s2; s2,s1=s1,s0
        power=s1*s1+s2*s2-coeff*s1*s2
        feats.append(round(math.log10(power+1e-9),4))
    return feats

def train(samples):
    sums=defaultdict(lambda:[0.0]*len(MEL_BANDS)); counts=defaultdict(int)
    for label,feats in samples:
        counts[label]+=1
        for i,v in enumerate(feats): sums[label][i]+=v
    return {l:[v/counts[l] for v in vals] for l,vals in sums.items()}

def predict(centroids, feats):
    return min(centroids, key=lambda l: sum((a-b)**2 for a,b in zip(centroids[l],feats)))

def run_demo(per_class=20, seed=42):
    data=[(label,mel_features(synth(freqs,seed+hash((label,i))%100000)))
          for label,freqs in CLASSES.items() for i in range(per_class)]
    random.Random(seed).shuffle(data); split=int(len(data)*0.75)
    centroids=train(data[:split]); test=data[split:]
    correct=sum(predict(centroids,f)==l for l,f in test)
    return {"mode":"synthetic demo (not real instrument recordings)",
      "classes":list(CLASSES),"train":split,"test":len(test),
      "synthetic_accuracy_pct":round(100*correct/len(test),1),
      "note":"Synthetic accuracy only. College project reported 96% on its own dataset; not re-measured here."}

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-class",type=int,default=20); a=ap.parse_args(argv)
    print(json.dumps(run_demo(a.per_class),indent=2)); return 0
if __name__=="__main__": sys.exit(main())
