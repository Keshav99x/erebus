import math
import pytest
from erebus.cooperative.channel import deliver, validate_profile
from erebus.cooperative.channel_runner import validate_config


def profile(**changes):
    return {'name':'fixture','loss_probability':0,'delay_min_ms':100,'delay_max_ms':100,'deadline_ms':100,'seeds':[11,42],**changes}


def test_inclusive_deadline_and_empty_links_are_not_losses():
    assert deliver(profile(),11,'scene',1,0,63)=={'status':'on_time','arrival_ms':100}
    assert deliver(profile(delay_min_ms=101,delay_max_ms=101),11,'scene',1,0,63)=={'status':'late','arrival_ms':101}
    assert deliver(profile(loss_probability=1),11,'scene',1,0,63)=={'status':'lost','arrival_ms':None}
    assert deliver(profile(loss_probability=1),11,'scene',1,0,0)=={'status':'not_sent','arrival_ms':None}
    assert deliver(profile(delay_min_ms=0,delay_max_ms=0,deadline_ms=0),11,'scene',1,0,63)['status']=='on_time'


def test_seeded_channel_is_paired_across_payloads_profiles_and_order():
    p=profile(loss_probability=.25,delay_min_ms=0,delay_max_ms=200)
    links=[(f'scene{i}',sender,receiver) for i in range(20) for sender,receiver in [(0,1),(1,0),(2,0)]]
    first={link:deliver(p,11,*link,63) for link in links}
    assert first=={link:deliver(p,11,*link,2048) for link in reversed(links)}
    assert any(first[l]!=deliver(p,42,*l,63) for l in links)
    for link in links:
        no_loss=deliver({**p,'loss_probability':0,'name':'other'},11,*link,63)
        if first[link]['status']!='lost':assert first[link]==no_loss
        assert 0<=no_loss['arrival_ms']<=200
    assert {v['status'] for v in first.values()}=={'lost','late','on_time'}


@pytest.mark.parametrize('changes',[
    {'loss_probability':float('nan')},{'loss_probability':float('inf')},{'loss_probability':-1},
    {'loss_probability':True},{'delay_min_ms':-1},{'delay_min_ms':101},
    {'delay_max_ms':100.5},{'deadline_ms':True},{'deadline_ms':2**32},
    {'seeds':[11,11]},{'seeds':[True]},{'seeds':[]},{'name':''},
])
def test_invalid_channel_profiles_rejected(changes):
    with pytest.raises(ValueError):validate_profile(profile(**changes))


def test_channel_context_and_validation_only_guard():
    for sender,receiver,length in [(0,0,63),(3,0,63),(1,0,-1),(1,0,True)]:
        with pytest.raises(ValueError):deliver(profile(),11,'scene',sender,receiver,length)
    with pytest.raises(ValueError):deliver(profile(),77,'scene',1,0,63)
    with pytest.raises(ValueError,match='test is sealed'):validate_config({'schema_version':1,'split':'test','profiles':[]})
    with pytest.raises(ValueError,match='controls required'):validate_config({'schema_version':1,'split':'val','profiles':[profile()]})
