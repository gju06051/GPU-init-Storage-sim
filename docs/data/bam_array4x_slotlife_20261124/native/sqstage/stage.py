from life import join,read
def check(p,n,rep):
    pages=join(p,n,rep)
    stages={x['tid']:x for x in read(p/'slot_sqstage.csv')}
    assert len(stages)==1024 and set(stages)=={x['owner_tid'] for x in pages}
    for x in pages:
        s=stages[x['owner_tid']]
        assert (s['sq_db'],s['ticket'])==(x['sq_db'],x['ticket'])
        a,b,c,d=s['ticket_pre'],s['ticket_post'],s['sqe_ready'],s['enqueue_return_poll_enter']
        assert x['slot_exit']<=a<=b<=c<=d<=x['primary_poll_return'] and b>0,(x,s)
        x.update(ticket_pre=a,ticket_post=b,sqe_ready=c,enqueue_return_poll_enter=d,
                 slot_to_ticket_pre=a-x['slot_exit'],ticket_operation=b-a,ticket_to_ready=c-b,
                 ready_to_db_pre=x['pub_pre']-c,ready_to_db_post=x['pub_post']-c,
                 ready_to_enqueue_return=d-c,db_pre_to_enqueue_return=d-x['pub_pre'],db_post_to_enqueue_return=d-x['pub_post'],
                 fetch_minus_enqueue_return=x['primary_fetch']-d,post_minus_poll_enter=x['primary_post']-d,
                 post_to_poll_start=max(0,d-x['primary_post']),post_and_enter_to_poll_return=x['primary_poll_return']-max(x['primary_post'],d),
                 enter_to_poll_return=x['primary_poll_return']-d,slot_to_db_pre=x['pub_pre']-x['slot_exit'],
                 post_to_poll_total=x['primary_poll_return']-x['primary_post'])
        assert x['slot_to_ticket_pre']+x['ticket_operation']+x['ticket_to_ready']+x['ready_to_db_pre']==x['slot_to_db_pre']
        assert x['post_to_poll_start']+x['post_and_enter_to_poll_return']==x['post_to_poll_total']
    return pages
