import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
import app
from detector import Detector
from evaluate import average_precision
from splits import make


class ProjectTests(unittest.TestCase):
    def test_unseen_sequences(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for seq in range(12):
                for name in ('images','labels'):
                    folder=root/name/str(seq); folder.mkdir(parents=True)
                    for j in range(8):
                        suffix='jpg' if name=='images' else 'txt'
                        (folder/f'{j}.{suffix}').write_text('0 .5 .5 .2 .2\n')
            make(root,root/'splits',41)
            a,b=(json.loads((root/'splits'/s/'frames.json').read_text()) for s in 'AB')
            self.assertEqual(sorted(sum(a.values(),[])),sorted(sum(b.values(),[])))
            groups=json.loads((root/'splits/B/sequences.json').read_text())
            for k,l in [('train','val'),('train','test'),('val','test')]:
                self.assertFalse(set(groups[k]) & set(groups[l]))
            self.assertEqual(len(set(sum(b.values(),[]))),96)

    def test_metric(self):
        self.assertEqual(average_precision([(.8,True)],1),1.)
        self.assertEqual(average_precision([(.9,False),(.8,True)],1),.5)
        self.assertEqual(average_precision([],3),0.)

    def test_image_api_matches_evaluator(self):
        model=Detector.__new__(Detector)
        model.class_id=0
        model.forward=lambda x:np.array([[[240,240],[240,240],[120,120],[120,120],[.9,.8]]])
        image=Image.new('RGB',(640,480))
        data=io.BytesIO(); image.save(data,'PNG')
        with patch.object(app,'engine',model):
            client=TestClient(app.app)
            result=client.post('/detect',files={'file':('sample.png',data.getvalue())})
            self.assertEqual(result.json(),model.detect(image,.25))
            self.assertEqual(result.json(),[dict(x1=240.,y1=160.,x2=400.,y2=320.,score=.9)])
            self.assertEqual(client.post('/detect',files={'file':('bad',b'bad')}).status_code,400)
            self.assertEqual(client.get('/health').status_code,200)
        with patch.object(app,'engine',None):
            self.assertEqual(client.get('/health').status_code,503)
