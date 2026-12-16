"""Run from the project root: python -m tests.test_reasoning (no ML imports)."""
from medvision.reasoning import (Action, Fact, WorkingMemory, forward_chain,
                                 run_reasoning, tier_for_score)

SAMPLE = dict(Mass=.7324, Nodule=.6765, Atelectasis=.6275, Effusion=.6189,
              Infiltration=.5269, Hernia=.5161, Pneumothorax=.5118,
              Fibrosis=.5086, Emphysema=.5048, Pneumonia=.5028,
              Consolidation=.5021, Pleural_Thickening=.4832,
              Cardiomegaly=.1687, Edema=.0016)


def test_real_sample():
    called=[]
    def fake_cam(label):
        called.append(label)
        return object()  # Stub only: does not claim real Grad-CAM testing.
    r=run_reasoning(SAMPLE, generate_gradcam=fake_cam)
    assert len(r['strong'])==4 and len(r['borderline'])==7 and len(r['below'])==3
    assert called==['Mass','Nodule','Atelectasis']
    assert r['skipped']==['Effusion'] and r['attempts']==3
    assert r['mark_for_review'] and not r['abstained']
    assert 'higher_score_finding(Mass)' in r['facts']
    assert 'many_near_threshold' in r['facts']
    assert any('Rule R3 fired' in line and 'many_near_threshold' in line for line in r['trace'])
    assert any('Rule R4 fired' in line and 'higher_score_finding(Mass)' in line for line in r['trace'])


def test_all_borderline():
    r=run_reasoning({n:.55 for n in SAMPLE})
    assert r['mark_for_review'] and r['withheld'] and not r['heatmaps']
    assert len(r['borderline'])==14 and r['attempts']==0
    assert 'NOT a normal result' in r['conclusion']


def test_one_strong():
    r=run_reasoning({'Mass':.60,'Nodule':.50,'Edema':.49},generate_gradcam=lambda _: object())
    assert r['strong']==['Mass'] and r['borderline']==['Nodule']
    assert list(r['heatmaps'])==['Mass'] and not r['withheld'] and not r['mark_for_review']
    assert tier_for_score(.50)=='Requires review' and tier_for_score(.60)=='AI-flagged'


def test_nothing_flagged():
    r=run_reasoning({n:.1 for n in SAMPLE})
    assert r['withheld'] and not r['mark_for_review'] and len(r['below'])==14
    assert 'NOT a normal result' in r['conclusion'] and r['attempts']==0


def test_invalid():
    def forbidden(_):
        raise AssertionError('Invalid image must not invoke a tool.')
    r=run_reasoning(SAMPLE,image_invalid=True,invalid_reason='Test invalid',generate_gradcam=forbidden)
    assert r['request_new_image'] and r['abstained'] and not r['tiers']
    assert r['attempts']==0 and not r['withheld']
    assert any('Rule R7 fired' in line for line in r['trace'])
    assert not any('Rule R1 fired' in line for line in r['trace'])


def test_loop_termination():
    m=WorkingMemory({'Mass':.9},facts={Fact('scores_ready')})
    forward_chain(m)
    count=len(m.trace.events)
    forward_chain(m)
    assert len(m.trace.events)==count and m.proposed=={Action('generate_gradcam','Mass')}
    try:
        forward_chain(WorkingMemory({'Mass':.9},facts={Fact('scores_ready')}),max_iterations=1)
    except RuntimeError:
        pass
    else:
        raise AssertionError('Inference guard did not trigger.')
    try:
        run_reasoning({'Mass':.9},generate_gradcam=lambda _:object(),max_steps=1)
    except RuntimeError:
        pass
    else:
        raise AssertionError('Agent guard did not trigger.')
    r=run_reasoning({n:.9 for n in SAMPLE},generate_gradcam=lambda _:None)
    assert len(r['failed'])==3 and len(r['skipped'])==11 and r['attempts']==3
    assert r['trace'][-1].startswith('Stop:')


if __name__=='__main__':
    for test in (test_real_sample,test_all_borderline,test_one_strong,test_nothing_flagged,test_invalid,test_loop_termination):
        test()
        print('PASS',test.__name__)
    print('All six reasoning tests passed.')
