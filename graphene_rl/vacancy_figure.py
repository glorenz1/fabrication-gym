"""Plot the sampled removal and reduced-system relaxation from saved product frames."""
import numpy as np
import plotly.graph_objects as go
from .beam_overlay import BeamGeometry


def vacancy_figure(env):
    product=env.terminal_damage_product
    si,removed=product["si_id"],product["removed_id"]
    before=product["pre_removal"]
    ids=np.array(before["atom_ids"]);z=np.array(before["species"])
    pre=np.array(before["positions_A"]);origin=pre[removed if si is None else si]
    focus=np.asarray(env.commands[-1]["command"]["focus"])
    beam=BeamGeometry((0,0,1),env.config.probe.convergence_mrad)
    def geometry(values):
        return origin+env.lattice.delta(np.asarray(values)-origin)
    def points(x,name,**kw):
        return go.Scatter3d(x=x[:,0],y=x[:,1],z=x[:,2],name=name,**kw)
    samples=[("Sampled knock-on · before removal",ids,z,pre,env.structure.graph,None,None)]
    active=np.asarray(product["active_ids"]);reduced_z=np.asarray(product["species"])
    for f in product["frames"]:
        bonds=np.asarray(f["bonds_by_atom_id"],dtype=int).reshape(-1,2)
        g=np.zeros((len(active),len(active)),bool)
        a,b=np.searchsorted(active,bonds).T;g[a,b]=True
        samples.append((f["phase"],active,reduced_z,np.asarray(f["positions_A"]),g,f["time_fs"],f["potential_eV"]))
    def traces(i):
        phase,ids,z,raw,graph,t,u=samples[i];x=geometry(raw);tr=[]
        a,b=np.nonzero(np.triu(graph,1))
        delta=env.lattice.delta(raw[b]-raw[a])
        lines=np.stack((x[a],x[a]+delta,np.full_like(x[a],np.nan)),axis=1).reshape(-1,3)
        tr.append(points(lines,"Bonds",mode="lines",line=dict(color="#a6abb2",width=3),hoverinfo="skip"))
        for species,name,color,size in ((6,"Carbon atoms","#747c83",5),(14,"Silicon atoms","#2775bf",9)):
            sel=z==species
            tr.append(points(x[sel],name,mode="markers",marker=dict(color=color,size=size),customdata=ids[sel],
                             hovertemplate=name+" · ID %{customdata}<extra></extra>"))
        tr.append(points(geometry(pre[[removed]]) if i==0 else np.empty((0,3)),"Sampled carbon",
                         mode="markers",marker=dict(color="#d37819",size=9,symbol="diamond"),customdata=[removed] if i==0 else []))
        tr.append(points(geometry(env.lattice.positions[[product["removed_site"]]]) if i else np.empty((0,3)),
                         "Vacancy reference site",mode="markers",marker=dict(color="#9b4777",symbol="x",size=6)))
        tr.extend(beam.traces(geometry(focus) if i==0 else None))
        return tr
    def title(i):
        phase,_,_,_,_,t,u=samples[i]
        return (f"{product['classification']} · C{removed} · {phase}<br><sup>"+
                ("Fixed +z incidence · discrete sampled event" if u is None else
                 f"{len(active)} interacting nuclei · {t:.2f} fs hold clock · reduced potential energy {u:.4f} eV")+"</sup>")
    frames=[go.Frame(name=str(i),data=traces(i),layout=go.Layout(title_text=title(i))) for i in range(len(samples))]
    fig=go.Figure(data=frames[0].data,frames=frames)
    opts=dict(mode="immediate",frame=dict(duration=220,redraw=True),transition=dict(duration=0))
    fig.update_layout(title_text=title(0),height=640,scene=dict(aspectmode="data",uirevision="vacancy",
        xaxis_title="x (Å)",yaxis_title="y (Å)",zaxis_title="z (Å)"),margin=dict(l=0,r=0,t=82,b=0),
        updatemenus=[dict(type="buttons",buttons=[dict(label="Play",method="animate",args=[None,opts]),
            dict(label="Pause",method="animate",args=[[None],dict(mode="immediate",frame=dict(duration=0,redraw=False))])]),
            dict(type="buttons",x=.35,buttons=[dict(label="Local Si view",method="relayout",
            args=[{f"scene.{axis}axis.range":[float(origin[j]-4),float(origin[j]+4)] for j,axis in enumerate("xyz")}]),
            dict(label="Whole sheet",method="relayout",args=[{f"scene.{axis}axis.autorange":True for axis in "xyz"}])])],
        sliders=[dict(active=0,steps=[dict(label=str(i),method="animate",args=[[str(i)],dict(mode="immediate",transition=dict(duration=0),frame=dict(duration=0,redraw=True))]) for i in range(len(frames))])])
    return fig
