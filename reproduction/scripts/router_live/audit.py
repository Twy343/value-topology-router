"""Portable excerpts from scripts/router_live/audit.py. Original functions retain their registered bodies."""



def required_stop(counts,first,seen,upper,arm):
    if upper==0:
        return "exhausted"
    if not counts:
        return None
    leader=max(counts,key=lambda a:(counts[a],-first[a]))
    lead=counts[leader]
    safe=lead>=upper and all(lead>v+upper or (lead==v+upper and first[leader]<first[a])
                              for a,v in counts.items() if a!=leader)
    if safe:
        return "certified"
    if arm=="unanimity":
        return "unanimous" if seen>=4 and lead==seen else None
    rival=max((v for a,v in counts.items() if a!=leader),default=0)
    return "margin" if lead-rival>=2 else None
