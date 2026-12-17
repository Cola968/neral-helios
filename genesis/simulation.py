from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json
import random

SIZE=24
NAMES=("Mira","Alex","Noah","Luna","Elias","Sofia","Jona","Ada","Lea","Finn","Iris","Theo")
TRAITS=("curious","careful","social","independent")

@dataclass
class Agent:
    name:str
    x:int
    y:int
    trait:str
    food:int=3
    wood:int=0
    energy:int=80
    hunger:int=0
    friends:dict[str,int]=field(default_factory=dict)
    memory:list[str]=field(default_factory=list)
    activity:str="waiting"

@dataclass
class World:
    seed:int=42
    day:int=1
    tick:int=0
    agents:list[Agent]=field(default_factory=list)
    food:dict[str,int]=field(default_factory=dict)
    trees:dict[str,int]=field(default_factory=dict)
    events:list[str]=field(default_factory=list)

    @classmethod
    def new(cls,seed:int=42)->World:
        rng=random.Random(seed)
        w=cls(seed=seed)
        for _ in range(90):
            x,y=rng.randrange(SIZE),rng.randrange(SIZE)
            w.food[f"{x},{y}"]=rng.randint(2,6)
        for _ in range(70):
            x,y=rng.randrange(SIZE),rng.randrange(SIZE)
            w.trees[f"{x},{y}"]=rng.randint(2,5)
        for i,name in enumerate(NAMES):
            w.agents.append(Agent(name,10+i%4,10+i//4,TRAITS[i%4]))
        w.events=["Tag 1: Zwölf Bewohner gründen eine Siedlung."]
        return w

    def record(self,message:str,agent:Agent|None=None):
        self.events.append(message)
        self.events=self.events[-200:]
        if agent:
            agent.memory.append(message)
            agent.memory=agent.memory[-20:]

    def step(self,steps:int=1):
        if not 1<=steps<=1000:
            raise ValueError("steps must be between 1 and 1000")
        for _ in range(steps):
            self.tick+=1
            if self.tick%24==0:
                self.day+=1
                rng=random.Random(self.seed+self.day)
                for _ in range(15):
                    key=f"{rng.randrange(SIZE)},{rng.randrange(SIZE)}"
                    self.food[key]=min(9,self.food.get(key,0)+2)
                self.record(f"Tag {self.day}: Neue Nahrung wächst.")
            for i,a in enumerate(self.agents):
                self._act(a,i)
        return self

    def _act(self,a:Agent,index:int):
        rng=random.Random(self.seed*1000003+self.tick*1009+index)
        a.hunger=min(100,a.hunger+2)
        key=f"{a.x},{a.y}"
        if a.hunger>=35 and a.food:
            a.food-=1
            a.hunger=max(0,a.hunger-45)
            a.activity="eating"
            return
        if a.energy<25:
            a.energy=min(100,a.energy+30)
            a.activity="resting"
            return
        if self.food.get(key,0) and a.food<5:
            self.food[key]-=1
            a.food+=1
            a.energy=max(0,a.energy-4)
            a.activity="foraging"
            if rng.randrange(8)==0:
                self.record(f"{a.name} sammelt Nahrung.",a)
            return
        if self.trees.get(key,0) and a.wood<4 and rng.randrange(3)==0:
            self.trees[key]-=1
            a.wood+=1
            a.energy=max(0,a.energy-7)
            a.activity="gathering wood"
            return
        nearby=[b for b in self.agents if b is not a and abs(b.x-a.x)+abs(b.y-a.y)<=1]
        if nearby and rng.randrange(4)==0:
            b=rng.choice(nearby)
            if a.food>=3 and b.food<=1:
                a.food-=1
                b.food+=1
                a.activity="sharing"
                self.record(f"{a.name} teilt Nahrung mit {b.name}.",a)
            else:
                a.friends[b.name]=min(100,a.friends.get(b.name,0)+1)
                b.friends[a.name]=min(100,b.friends.get(a.name,0)+1)
                a.activity="talking"
                if rng.randrange(5)==0:
                    self.record(f"{a.name} spricht mit {b.name}.",a)
            return
        dx,dy=rng.choice(((0,1),(0,-1),(1,0),(-1,0)))
        a.x=max(0,min(SIZE-1,a.x+dx))
        a.y=max(0,min(SIZE-1,a.y+dy))
        a.energy=max(0,a.energy-2)
        a.activity="exploring"

    def save(self,path:str|Path):
        p=Path(path)
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(asdict(self),ensure_ascii=False,indent=2),encoding="utf-8")

    @classmethod
    def load(cls,path:str|Path)->World:
        data=json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data,dict) or set(data)!=set(cls.__dataclass_fields__):
            raise ValueError("invalid world save")
        data["agents"]=[Agent(**a) for a in data["agents"]]
        return cls(**data)
