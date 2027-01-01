import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from classifier import CLASSES, mel_features, synth, train, predict, run_demo
class T(unittest.TestCase):
 def test_feature_shape(self): self.assertEqual(len(mel_features(synth((220,440),1))),10)
 def test_predict_own_class(self):
  samples=[(l,mel_features(synth(f,100+i))) for l,f in CLASSES.items() for i in range(5)]
  c=train(samples)
  for l,f in CLASSES.items(): self.assertEqual(predict(c,mel_features(synth(f,999))),l)
 def test_demo_runs(self):
  r=run_demo(per_class=8); self.assertEqual(r["train"]+r["test"],32)
  self.assertGreaterEqual(r["synthetic_accuracy_pct"],75.0)
if __name__=="__main__": unittest.main()
