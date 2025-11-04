# maze_algorithms_visualizer.py
# Maze + Dijkstra + QuickSort + MergeSort visualizer using pygame
# Save as maze_algorithms_visualizer.py and run with `python maze_algorithms_visualizer.py`

import pygame
import random
import sys
from heapq import heappush, heappop
from collections import deque
from typing import List, Tuple, Generator

# ---------- Configuration ----------
WINDOW_W, WINDOW_H = 1100, 700
FPS = 60

# Maze grid (left panel)
GRID_COLS, GRID_ROWS = 31, 31  # must be odd for generator to produce walls nicely
CELL_SIZE = 18
MAZE_OFFSET_X = 20
MAZE_OFFSET_Y = 20
MAZE_AREA_W = GRID_COLS * CELL_SIZE
MAZE_AREA_H = GRID_ROWS * CELL_SIZE

# Sorting visualization (right panel)
SORT_PANEL_X = MAZE_OFFSET_X + MAZE_AREA_W + 20
SORT_PANEL_W = WINDOW_W - SORT_PANEL_X - 20
SORT_PANEL_H = WINDOW_H - 40

ARR_LEN = 40
BAR_W = SORT_PANEL_W // ARR_LEN
BAR_MAX_H = SORT_PANEL_H - 120

# Colors
WHITE = (255,255,255)
BLACK = (0,0,0)
GRAY = (200,200,200)
DARK = (40,40,40)
BLUE = (70,130,180)
GREEN = (60,180,75)
ORANGE = (255,165,0)
RED = (220,20,60)
YELLOW = (245,245,66)
PURPLE = (138,43,226)

pygame.init()
font = pygame.font.SysFont("consolas", 18)
small_font = pygame.font.SysFont("consolas", 14)
screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
pygame.display.set_caption("Maze + Dijkstra + QuickSort + MergeSort Visualizer")
clock = pygame.time.Clock()

# ---------- Maze utilities ----------
def make_grid(cols:int, rows:int) -> List[List[int]]:
    """0 = wall, 1 = passage"""
    grid = [[0 for _ in range(cols)] for _ in range(rows)]
    return grid

def neighbors(cell: Tuple[int,int], cols:int, rows:int):
    x, y = cell
    for dx, dy in ((2,0),(-2,0),(0,2),(0,-2)):
        nx, ny = x+dx, y+dy
        if 0 <= nx < cols and 0 <= ny < rows:
            yield (nx, ny)

def carve_maze(grid: List[List[int]], cols:int, rows:int, start=(1,1)):
    # recursive backtracker (iterative using stack)
    stack = [start]
    grid[start[1]][start[0]] = 1
    while stack:
        cell = stack[-1]
        nbrs = [n for n in neighbors(cell, cols, rows) if grid[n[1]][n[0]] == 0]
        if nbrs:
            n = random.choice(nbrs)
            # remove wall between
            mx, my = (cell[0]+n[0])//2, (cell[1]+n[1])//2
            grid[my][mx] = 1
            grid[n[1]][n[0]] = 1
            stack.append(n)
        else:
            stack.pop()
    return grid

def grid_to_pixel(x:int, y:int):
    return MAZE_OFFSET_X + x * CELL_SIZE, MAZE_OFFSET_Y + y * CELL_SIZE

# ---------- Dijkstra ----------
def dijkstra_on_grid(grid:List[List[int]], start:Tuple[int,int], end:Tuple[int,int]) -> Generator:
    """
    Generator that yields states for visualization.
    grid is 0/1 (0 wall, 1 passage).
    start/end are grid coordinates.
    Yields dictionaries with 'visit' or 'path' keys to visualize.
    """
    cols = len(grid[0])
    rows = len(grid)
    dist = { (x,y): float('inf') for y in range(rows) for x in range(cols) if grid[y][x]==1 }
    prev = {}
    dist[start] = 0
    pq = [(0, start)]
    visited_order = []
    while pq:
        d, u = heappop(pq)
        if d != dist[u]: continue
        visited_order.append(u)
        yield {"visit": u}
        if u == end:
            break
        ux, uy = u
        for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):
            vx, vy = ux+dx, uy+dy
            if 0 <= vx < cols and 0 <= vy < rows and grid[vy][vx]==1:
                alt = d + 1
                if alt < dist[(vx,vy)]:
                    dist[(vx,vy)] = alt
                    prev[(vx,vy)] = u
                    heappush(pq, (alt, (vx,vy)))
                    # visualize push
                    yield {"push": (vx,vy)}
    # reconstruct path
    path = []
    cur = end
    if cur in prev or cur == start:
        while cur != start:
            path.append(cur)
            cur = prev[cur]
        path.append(start)
        path.reverse()
    yield {"path": path}
    return

# ---------- Sorting visualizers yield steps ----------
def quicksort_steps(arr: List[int]) -> Generator:
    """Yield tuples describing actions: ('compare', i, j), ('swap', i, j), ('set', i, val)"""
    a = arr[:]
    def qs(l, r):
        if l >= r: 
            return
        pivot = a[(l+r)//2]
        i, j = l, r
        while i <= j:
            while a[i] < pivot:
                yield ('compare', i, (l+r)//2)
                i += 1
            while a[j] > pivot:
                yield ('compare', j, (l+r)//2)
                j -= 1
            if i <= j:
                a[i], a[j] = a[j], a[i]
                yield ('swap', i, j)
                i += 1
                j -= 1
        yield from qs(l, j)
        yield from qs(i, r)
    yield ('start', a[:])
    yield from qs(0, len(a)-1)
    yield ('done', a[:])

def mergesort_steps(arr: List[int]) -> Generator:
    a = arr[:]
    n = len(a)
    aux = [0]*n
    def ms(l, r):
        if l >= r:
            return
        mid = (l+r)//2
        yield from ms(l, mid)
        yield from ms(mid+1, r)
        i, j, k = l, mid+1, l
        while i <= mid and j <= r:
            yield ('compare', i, j)
            if a[i] <= a[j]:
                aux[k] = a[i]; i+=1
            else:
                aux[k] = a[j]; j+=1
            k+=1
        while i <= mid:
            aux[k] = a[i]; i+=1; k+=1
        while j <= r:
            aux[k] = a[j]; j+=1; k+=1
        for idx in range(l, r+1):
            a[idx] = aux[idx]
            yield ('set', idx, a[idx])
    yield ('start', a[:])
    if n>0:
        yield from ms(0, n-1)
    yield ('done', a[:])

# ---------- UI Drawing ----------
def draw_text(surf, text, pos, color=BLACK, fontobj=None):
    if not fontobj:
        fontobj = font
    img = fontobj.render(text, True, color)
    surf.blit(img, pos)

def draw_maze(surf, grid, start=None, end=None, visited=set(), frontier=set(), path=[]):
    cols = len(grid[0]); rows = len(grid)
    for y in range(rows):
        for x in range(cols):
            px, py = grid_to_pixel(x,y)
            rect = pygame.Rect(px, py, CELL_SIZE, CELL_SIZE)
            if grid[y][x] == 0:
                pygame.draw.rect(surf, DARK, rect)
            else:
                pygame.draw.rect(surf, WHITE, rect)
            # cell border
            pygame.draw.rect(surf, GRAY, rect, 1)
    # visited
    for (vx,vy) in visited:
        px, py = grid_to_pixel(vx, vy)
        pygame.draw.rect(surf, (200,230,255), (px, py, CELL_SIZE, CELL_SIZE))
    # frontier
    for (fx,fy) in frontier:
        px, py = grid_to_pixel(fx, fy)
        pygame.draw.rect(surf, (180,220,220), (px, py, CELL_SIZE, CELL_SIZE))
    # path
    for (pxc, pyc) in path:
        px, py = grid_to_pixel(pxc, pyc)
        pygame.draw.rect(surf, ORANGE, (px, py, CELL_SIZE, CELL_SIZE))
    # start and end
    if start:
        sx, sy = grid_to_pixel(*start)
        pygame.draw.rect(surf, GREEN, (sx, sy, CELL_SIZE, CELL_SIZE))
    if end:
        ex, ey = grid_to_pixel(*end)
        pygame.draw.rect(surf, RED, (ex, ey, CELL_SIZE, CELL_SIZE))

def draw_sort_panel(surf, arr, highlights=None, title="Sorting"):
    # panel border
    panel_rect = pygame.Rect(SORT_PANEL_X, 20, SORT_PANEL_W, SORT_PANEL_H)
    pygame.draw.rect(surf, (245,245,245), panel_rect)
    pygame.draw.rect(surf, GRAY, panel_rect, 2)
    draw_text(surf, title, (SORT_PANEL_X+10, 25))
    # draw bars
    maxv = max(arr) if arr else 1
    for i, v in enumerate(arr):
        bx = SORT_PANEL_X + 10 + i*BAR_W
        bar_h = int((v / maxv) * BAR_MAX_H) if maxv>0 else 1
        by = 80 + (BAR_MAX_H - bar_h)
        rect = pygame.Rect(bx, by, BAR_W-2, bar_h)
        color = BLUE
        if highlights:
            if ('compare' in highlights and i in highlights['compare']):
                color = YELLOW
            if ('swap' in highlights and i in highlights['swap']):
                color = RED
            if ('set' in highlights and i in highlights['set']):
                color = PURPLE
        pygame.draw.rect(surf, color, rect)
    # labels
    draw_text(surf, "Array:", (SORT_PANEL_X+10, 55), DARK)
    draw_text(surf, "Controls: 1-QSort 2-MSort 3-Dijkstra G-NewMaze R-Reset SPACE-Pause", (SORT_PANEL_X+10, SORT_PANEL_H-30), DARK, small_font)

# ---------- Helpers ----------
def random_array(n:int, maxv:int=100):
    return [random.randint(1, maxv) for _ in range(n)]

# ---------- Main ----------
def main():
    # prepare maze
    cols, rows = GRID_COLS, GRID_ROWS
    grid = make_grid(cols, rows)
    # initialize every cell as wall and then carve passages only at odd indices
    for y in range(rows):
        for x in range(cols):
            grid[y][x] = 0
    carve_maze(grid, cols, rows, start=(1,1))

    # define start & end in cell coords (must be passages). We'll choose corners near edges
    start_cell = (1,1)
    end_cell = (cols-2, rows-2)
    # if end isn't passage (should be), ensure it's open
    if grid[end_cell[1]][end_cell[0]] == 0:
        grid[end_cell[1]][end_cell[0]] = 1

    # sorting setup
    arr = random_array(ARR_LEN, 100)
    sorting_gen = None
    sorting_mode = None  # 'q' or 'm'
    sort_highlights = {}
    paused = False

    # dijkstra setup
    dijkstra_gen = None
    visited = set()
    frontier = set()
    path = []
    dijkstra_running = False

    running = True
    while running:
        clock.tick(FPS)
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_1:
                    # start quicksort
                    arr = random_array(ARR_LEN, 100)
                    sorting_gen = quicksort_steps(arr[:])
                    sorting_mode = 'q'
                    sort_highlights = {}
                    paused = False
                elif ev.key == pygame.K_2:
                    arr = random_array(ARR_LEN, 100)
                    sorting_gen = mergesort_steps(arr[:])
                    sorting_mode = 'm'
                    sort_highlights = {}
                    paused = False
                elif ev.key == pygame.K_3:
                    # start dijkstra generator
                    dijkstra_gen = dijkstra_on_grid(grid, start_cell, end_cell)
                    visited = set()
                    frontier = set()
                    path = []
                    dijkstra_running = True
                    paused = False
                elif ev.key == pygame.K_g:
                    # generate new maze and reset everything
                    grid = make_grid(cols, rows)
                    for y in range(rows):
                        for x in range(cols):
                            grid[y][x] = 0
                    carve_maze(grid, cols, rows, start=(1,1))
                    start_cell = (1,1)
                    end_cell = (cols-2, rows-2)
                    if grid[end_cell[1]][end_cell[0]] == 0:
                        grid[end_cell[1]][end_cell[0]] = 1
                    visited = set(); frontier = set(); path = []
                elif ev.key == pygame.K_r:
                    arr = random_array(ARR_LEN, 100)
                    sorting_gen = None
                    sorting_mode = None
                    sort_highlights = {}
                    dijkstra_gen = None
                    visited = set(); frontier = set(); path = []
                    paused = False
                elif ev.key == pygame.K_SPACE:
                    paused = not paused

        # Advance sorting step if active
        if sorting_gen and not paused:
            try:
                step = next(sorting_gen)
                # handle step types
                if isinstance(step, tuple):
                    typ = step[0]
                    if typ == 'start':
                        arr = step[1][:]
                    elif typ == 'compare':
                        i, j = step[1], step[2]
                        sort_highlights = {'compare': {i, j}}
                    elif typ == 'swap':
                        i, j = step[1], step[2]
                        arr[i], arr[j] = arr[j], arr[i]
                        sort_highlights = {'swap': {i, j}}
                    elif typ == 'set':
                        idx, val = step[1], step[2]
                        arr[idx] = val
                        sort_highlights = {'set': {idx}}
                    elif typ == 'done':
                        arr = step[1][:]
                        sort_highlights = {}
                        sorting_gen = None
                        sorting_mode = None
                else:
                    sort_highlights = {}
            except StopIteration:
                sorting_gen = None
                sorting_mode = None
            except Exception as e:
                print("Sorting generator error:", e)
                sorting_gen = None
                sorting_mode = None

        # Advance dijkstra generator if active
        if dijkstra_gen and not paused and dijkstra_running:
            try:
                step = next(dijkstra_gen)
                if 'visit' in step:
                    visited.add(step['visit'])
                    # remove from frontier if present
                    frontier.discard(step['visit'])
                if 'push' in step:
                    frontier.add(step['push'])
                if 'path' in step:
                    path = step['path']
                    dijkstra_running = False
                    # remove visited frontier highlights for clarity
                    frontier.clear()
            except StopIteration:
                dijkstra_gen = None
                dijkstra_running = False
            except Exception as e:
                print("Dijkstra gen error:", e)
                dijkstra_gen = None
                dijkstra_running = False

        # Draw everything
        screen.fill((230,230,250))
        # Maze area background
        pygame.draw.rect(screen, (245,245,245), (MAZE_OFFSET_X-4, MAZE_OFFSET_Y-4, MAZE_AREA_W+8, MAZE_AREA_H+8))
        draw_maze(screen, grid, start_cell, end_cell, visited, frontier, path)

        # Sort panel
        draw_sort_panel(screen, arr, highlights=sort_highlights, title="Sorting Visualizer (Right Panel)")

        # On-screen info
        draw_text(screen, "Left: Maze (Dijkstra). Right: Sorting (Quick/Merge).", (MAZE_OFFSET_X, MAZE_OFFSET_Y + MAZE_AREA_H + 8))
        draw_text(screen, "Keys: 1-QuickSort 2-MergeSort 3-Dijkstra  G-NewMaze  R-Reset  SPACE-Pause  ESC-Quit", (MAZE_OFFSET_X, MAZE_OFFSET_Y + MAZE_AREA_H + 28), DARK, small_font)
        # status
        status = "Idle"
        if sorting_gen:
            status = "Sorting: QuickSort" if sorting_mode=='q' else "Sorting: MergeSort"
        if dijkstra_running:
            status = "Dijkstra running..."
        draw_text(screen, f"Status: {status}", (SORT_PANEL_X, SORT_PANEL_H + 5))

        pygame.display.flip()

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
