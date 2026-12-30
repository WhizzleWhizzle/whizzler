# Paired 200 — Rust vs Blood vs Whizzler

200 standalone compute benchmarks with identical Rust (`main.rs`) and Blood (`src/<name>.blood`) implementations, each in its own folder.

Measured single-threaded on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler [`00193707`](https://github.com/WhizzleWhizzle/whizzler/tree/001937079259afc35d6c42ff3086d8705c75ca65) with zero LLVM fallbacks). Every benchmark produced bit-identical checksums across all three builds.

| Summary (200 benchmarks) | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| **Total median time** | 70.70 ms | 73.83 ms | **50.56 ms** |
| **Whizzler faster** | **189 / 200** (−28.5%) | **193 / 200** (−31.5%) | — |

## Run them yourself

```sh
python3 bench/paired200 --case mandelbrot --trials 6
python3 bench/paired200 --trials 6
python3 bench/paired200 --verify-only
```

## All 200 benchmarks

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| [`mandelbrot`](mandelbrot/) | 533.3 µs | 523.3 µs | **170.0 µs** |
| [`julia`](julia/) | 439.8 µs | 440.6 µs | **168.9 µs** |
| [`burning_ship`](burning_ship/) | 1,015.3 µs | 1,028.7 µs | **297.2 µs** |
| [`newton`](newton/) | 370.4 µs | 371.7 µs | **299.5 µs** |
| [`mandelbulb`](mandelbulb/) | 1,808.8 µs | 1,809.8 µs | **1,091.3 µs** |
| [`sierpinski`](sierpinski/) | 20.7 µs | 22.7 µs | **7.1 µs** |
| [`koch_snowflake`](koch_snowflake/) | 123.6 µs | 121.2 µs | **74.7 µs** |
| [`dragon`](dragon/) | 126.2 µs | 132.3 µs | **48.5 µs** |
| [`barnsley_fern`](barnsley_fern/) | 242.9 µs | 239.5 µs | **158.7 µs** |
| [`fractal_tree`](fractal_tree/) | 64.2 µs | 68.6 µs | **44.3 µs** |
| [`boids`](boids/) | 220.3 µs | 197.1 µs | **183.3 µs** |
| [`murmuration`](murmuration/) | 503.0 µs | **484.8 µs** | 490.0 µs |
| [`ant_colony`](ant_colony/) | 875.2 µs | 900.1 µs | **714.2 µs** |
| [`particle_swarm`](particle_swarm/) | 362.7 µs | 356.1 µs | **268.0 µs** |
| [`predator_prey`](predator_prey/) | 135.9 µs | 137.4 µs | **120.7 µs** |
| [`bee_colony`](bee_colony/) | 462.5 µs | 456.2 µs | **340.7 µs** |
| [`firefly`](firefly/) | 1,212.2 µs | 1,173.9 µs | **1,068.4 µs** |
| [`physarum`](physarum/) | 425.6 µs | 459.9 µs | **257.6 µs** |
| [`vicsek`](vicsek/) | 213.6 µs | 193.1 µs | **179.6 µs** |
| [`game_of_life`](game_of_life/) | 901.0 µs | 760.5 µs | **111.4 µs** |
| [`bfs`](bfs/) | 23.0 µs | 24.1 µs | **22.1 µs** |
| [`dfs`](dfs/) | 18.0 µs | 18.7 µs | **17.1 µs** |
| [`dijkstra`](dijkstra/) | 1,193.7 µs | 1,356.2 µs | **1,000.6 µs** |
| [`astar`](astar/) | 840.8 µs | 959.7 µs | **697.7 µs** |
| [`bidirectional_bfs`](bidirectional_bfs/) | **27.9 µs** | 28.8 µs | 31.1 µs |
| [`bellman_ford`](bellman_ford/) | 43.8 µs | 53.0 µs | **32.9 µs** |
| [`floyd_warshall`](floyd_warshall/) | 179.1 µs | 210.5 µs | **85.3 µs** |
| [`jump_point`](jump_point/) | 590.8 µs | 628.9 µs | **459.1 µs** |
| [`prim`](prim/) | 79.6 µs | 79.8 µs | **37.8 µs** |
| [`kruskal`](kruskal/) | 91.3 µs | 92.3 µs | **50.0 µs** |
| [`n_queens`](n_queens/) | 784.5 µs | 818.9 µs | **0.0 µs** |
| [`sudoku`](sudoku/) | 549.5 µs | 749.2 µs | **472.0 µs** |
| [`hanoi`](hanoi/) | 107.9 µs | 90.7 µs | **88.2 µs** |
| [`knights_tour`](knights_tour/) | 10,231.3 µs | 8,494.1 µs | **8,273.2 µs** |
| [`fibonacci`](fibonacci/) | 80.7 µs | 110.0 µs | **55.8 µs** |
| [`ackermann`](ackermann/) | 443.3 µs | 469.0 µs | **0.0 µs** |
| [`alpha_beta`](alpha_beta/) | 222.9 µs | 257.7 µs | **212.6 µs** |
| [`dancing_links`](dancing_links/) | 436.6 µs | 544.6 µs | **316.4 µs** |
| [`recursive_maze`](recursive_maze/) | 29.1 µs | 28.7 µs | **25.9 µs** |
| [`traveling_salesman`](traveling_salesman/) | 62.0 µs | 63.2 µs | **60.4 µs** |
| [`n_body`](n_body/) | 270.0 µs | 271.4 µs | **207.7 µs** |
| [`barnes_hut`](barnes_hut/) | **1,689.4 µs** | 1,736.6 µs | 1,690.0 µs |
| [`sph`](sph/) | 422.9 µs | 417.8 µs | **281.5 µs** |
| [`verlet_cloth`](verlet_cloth/) | 1,164.4 µs | 1,187.1 µs | **1,160.7 µs** |
| [`lattice_boltzmann`](lattice_boltzmann/) | 289.3 µs | 291.5 µs | **259.6 µs** |
| [`molecular_dynamics`](molecular_dynamics/) | 136.9 µs | 114.7 µs | **110.7 µs** |
| [`falling_sand`](falling_sand/) | 180.1 µs | 184.6 µs | **135.9 µs** |
| [`spring_mass`](spring_mass/) | 45.6 µs | 40.7 µs | **34.5 µs** |
| [`double_pendulum`](double_pendulum/) | 464.3 µs | 467.2 µs | **424.8 µs** |
| [`particle_collision`](particle_collision/) | 236.9 µs | 671.1 µs | **151.4 µs** |
| [`ray_tracing`](ray_tracing/) | 610.1 µs | 597.9 µs | **586.9 µs** |
| [`path_tracing`](path_tracing/) | 1,498.4 µs | **1,492.6 µs** | 1,603.4 µs |
| [`ray_marching`](ray_marching/) | 1,478.3 µs | 1,476.1 µs | **1,035.0 µs** |
| [`rasterization`](rasterization/) | 243.0 µs | 424.1 µs | **239.8 µs** |
| [`marching_cubes`](marching_cubes/) | 132.5 µs | 129.1 µs | **116.2 µs** |
| [`perlin`](perlin/) | 71.4 µs | 92.0 µs | **34.7 µs** |
| [`simplex`](simplex/) | 137.4 µs | 166.1 µs | **134.5 µs** |
| [`voronoi`](voronoi/) | 788.8 µs | 916.7 µs | **725.3 µs** |
| [`delaunay`](delaunay/) | 181.4 µs | 245.2 µs | **167.3 µs** |
| [`bvh`](bvh/) | 292.9 µs | 306.5 µs | **274.5 µs** |
| [`quicksort`](quicksort/) | 332.1 µs | 337.8 µs | **300.0 µs** |
| [`merge_sort`](merge_sort/) | 435.1 µs | 432.9 µs | **425.4 µs** |
| [`heap_sort`](heap_sort/) | 204.9 µs | 205.1 µs | **196.7 µs** |
| [`radix_sort`](radix_sort/) | 64.7 µs | 68.2 µs | **42.1 µs** |
| [`timsort`](timsort/) | 335.0 µs | 346.9 µs | **245.3 µs** |
| [`bitonic_sort`](bitonic_sort/) | 951.5 µs | 851.2 µs | **445.7 µs** |
| [`shell_sort`](shell_sort/) | 628.7 µs | 628.1 µs | **551.3 µs** |
| [`counting_sort`](counting_sort/) | 150.2 µs | 152.4 µs | **122.3 µs** |
| [`quickselect`](quickselect/) | 76.5 µs | 79.4 µs | **57.8 µs** |
| [`binary_search`](binary_search/) | 76.9 µs | 79.4 µs | **58.7 µs** |
| [`levenshtein`](levenshtein/) | 334.5 µs | 348.5 µs | **228.7 µs** |
| [`lcs`](lcs/) | 206.3 µs | 175.7 µs | **135.5 µs** |
| [`smith_waterman`](smith_waterman/) | 487.0 µs | 495.1 µs | **354.1 µs** |
| [`needleman_wunsch`](needleman_wunsch/) | 334.6 µs | 345.2 µs | **333.5 µs** |
| [`dynamic_time_warping`](dynamic_time_warping/) | 337.0 µs | 340.6 µs | **198.0 µs** |
| [`knapsack`](knapsack/) | 164.1 µs | 235.1 µs | **64.7 µs** |
| [`matrix_chain`](matrix_chain/) | 265.5 µs | 312.8 µs | **198.8 µs** |
| [`kmp`](kmp/) | 378.3 µs | 365.5 µs | **284.9 µs** |
| [`aho_corasick`](aho_corasick/) | 344.6 µs | 355.6 µs | **172.6 µs** |
| [`boyer_moore`](boyer_moore/) | 376.6 µs | 349.8 µs | **188.4 µs** |
| [`gemm`](gemm/) | 152.0 µs | 169.5 µs | **112.9 µs** |
| [`fft`](fft/) | 78.2 µs | 83.4 µs | **60.9 µs** |
| [`dct`](dct/) | 220.9 µs | 228.7 µs | **201.6 µs** |
| [`gaussian_elimination`](gaussian_elimination/) | 151.4 µs | 149.5 µs | **120.2 µs** |
| [`lu`](lu/) | 189.7 µs | 159.3 µs | **122.0 µs** |
| [`cholesky`](cholesky/) | 217.2 µs | 228.6 µs | **134.6 µs** |
| [`jacobi`](jacobi/) | 152.2 µs | 176.7 µs | **141.6 µs** |
| [`gauss_seidel`](gauss_seidel/) | 686.1 µs | 690.6 µs | **452.1 µs** |
| [`monte_carlo_pi`](monte_carlo_pi/) | 1,220.4 µs | 1,781.2 µs | **228.7 µs** |
| [`sieve`](sieve/) | 273.6 µs | 234.9 µs | **159.4 µs** |
| [`gaussian_blur`](gaussian_blur/) | 104.8 µs | 115.9 µs | **68.8 µs** |
| [`sobel`](sobel/) | 101.2 µs | 257.2 µs | **61.9 µs** |
| [`canny`](canny/) | 356.6 µs | 414.9 µs | **303.2 µs** |
| [`median`](median/) | 678.1 µs | 724.8 µs | **160.5 µs** |
| [`flood_fill`](flood_fill/) | 171.8 µs | 197.1 µs | **153.9 µs** |
| [`seam_carving`](seam_carving/) | 662.0 µs | 1,288.7 µs | **588.3 µs** |
| [`gray_scott`](gray_scott/) | 363.1 µs | 379.2 µs | **301.8 µs** |
| [`wave_function_collapse`](wave_function_collapse/) | 554.5 µs | 554.4 µs | **279.8 µs** |
| [`hydraulic_erosion`](hydraulic_erosion/) | 766.2 µs | 868.1 µs | **703.1 µs** |
| [`diamond_square`](diamond_square/) | 312.4 µs | 319.6 µs | **199.1 µs** |
| [`fenwick`](fenwick/) | 222.8 µs | 222.1 µs | **201.9 µs** |
| [`segment_min`](segment_min/) | 460.1 µs | 470.0 µs | **400.5 µs** |
| [`prefix_trie`](prefix_trie/) | 234.0 µs | 235.0 µs | **186.2 µs** |
| [`disjoint_sets`](disjoint_sets/) | 171.1 µs | 168.5 µs | **115.6 µs** |
| [`window_max`](window_max/) | 161.2 µs | 165.9 µs | **125.1 µs** |
| [`open_counter`](open_counter/) | 205.0 µs | 202.6 µs | **178.5 µs** |
| [`lru_cache`](lru_cache/) | 112.0 µs | 112.3 µs | **86.5 µs** |
| [`rank_tree`](rank_tree/) | **513.4 µs** | 558.2 µs | 529.9 µs |
| [`event_heap`](event_heap/) | 180.5 µs | **177.4 µs** | 185.9 µs |
| [`sparse_table`](sparse_table/) | 198.0 µs | 201.9 µs | **156.8 µs** |
| [`z_search`](z_search/) | 266.5 µs | 272.0 µs | **165.1 µs** |
| [`manacher`](manacher/) | 172.1 µs | 171.2 µs | **117.3 µs** |
| [`glob_match`](glob_match/) | 110.0 µs | 147.9 µs | **67.5 µs** |
| [`burrows_wheeler`](burrows_wheeler/) | 74.4 µs | 125.3 µs | **67.5 µs** |
| [`lzss`](lzss/) | 485.2 µs | 505.1 µs | **455.5 µs** |
| [`move_to_front`](move_to_front/) | 244.8 µs | 249.9 µs | **223.3 µs** |
| [`packbits`](packbits/) | 155.8 µs | 160.5 µs | **116.0 µs** |
| [`csv_scan`](csv_scan/) | 88.8 µs | 88.0 µs | **64.1 µs** |
| [`utf8_decode`](utf8_decode/) | 218.5 µs | 222.6 µs | **190.8 µs** |
| [`parenthesis_span`](parenthesis_span/) | 120.0 µs | 120.0 µs | **86.8 µs** |
| [`critical_path`](critical_path/) | 177.9 µs | 185.2 µs | **121.4 µs** |
| [`strong_components`](strong_components/) | 319.1 µs | 324.7 µs | **163.4 µs** |
| [`bridges`](bridges/) | 287.8 µs | 300.4 µs | **135.2 µs** |
| [`bipartite_matching`](bipartite_matching/) | 85.9 µs | 87.8 µs | **71.6 µs** |
| [`max_flow`](max_flow/) | 45.4 µs | 50.2 µs | **40.1 µs** |
| [`pagerank`](pagerank/) | 72.6 µs | 77.5 µs | **58.9 µs** |
| [`greedy_coloring`](greedy_coloring/) | 276.1 µs | 274.6 µs | **118.3 µs** |
| [`triangle_count`](triangle_count/) | 251.3 µs | 262.6 µs | **166.7 µs** |
| [`reachability`](reachability/) | 93.2 µs | 63.0 µs | **50.4 µs** |
| [`euler_circuit`](euler_circuit/) | **250.2 µs** | 256.1 µs | 252.7 µs |
| [`stable_matching`](stable_matching/) | 191.5 µs | 194.4 µs | **77.2 µs** |
| [`hungarian`](hungarian/) | 269.3 µs | 307.2 µs | **240.0 µs** |
| [`interval_profit`](interval_profit/) | 247.5 µs | **218.5 µs** | 219.9 µs |
| [`first_fit`](first_fit/) | 160.0 µs | 164.3 µs | **78.9 µs** |
| [`coin_change`](coin_change/) | 111.1 µs | 131.5 µs | **87.1 µs** |
| [`rod_cut`](rod_cut/) | 92.0 µs | 159.9 µs | **77.5 µs** |
| [`optimal_bst`](optimal_bst/) | 70.4 µs | 104.3 µs | **57.5 µs** |
| [`set_cover`](set_cover/) | 364.8 µs | 367.0 µs | **89.7 µs** |
| [`job_deadlines`](job_deadlines/) | 163.6 µs | 172.5 µs | **64.3 µs** |
| [`flow_shop`](flow_shop/) | 303.4 µs | 301.2 µs | **237.6 µs** |
| [`bollinger`](bollinger/) | 50.8 µs | 52.3 µs | **35.2 µs** |
| [`rsi`](rsi/) | 69.3 µs | 70.2 µs | **52.4 µs** |
| [`macd`](macd/) | 53.4 µs | 53.6 µs | **34.7 µs** |
| [`volume_bars`](volume_bars/) | 119.9 µs | 120.8 µs | **77.2 µs** |
| [`drawdown`](drawdown/) | 109.9 µs | 110.5 µs | **38.1 µs** |
| [`trailing_stop`](trailing_stop/) | 119.6 µs | 121.0 µs | **46.4 µs** |
| [`fifo_pnl`](fifo_pnl/) | 194.1 µs | 195.8 µs | **157.2 µs** |
| [`order_book`](order_book/) | 253.9 µs | 248.4 µs | **208.5 µs** |
| [`rolling_beta`](rolling_beta/) | 152.0 µs | 169.2 µs | **69.2 µs** |
| [`grid_strategies`](grid_strategies/) | 288.5 µs | 282.1 µs | **272.0 µs** |
| [`fir`](fir/) | 91.8 µs | 120.5 µs | **44.8 µs** |
| [`biquad`](biquad/) | 133.3 µs | 134.4 µs | **91.6 µs** |
| [`resample`](resample/) | 59.6 µs | 61.1 µs | **36.6 µs** |
| [`pitch_lag`](pitch_lag/) | 82.4 µs | 82.5 µs | **47.2 µs** |
| [`haar`](haar/) | 107.1 µs | 103.8 µs | **66.3 µs** |
| [`goertzel`](goertzel/) | 413.5 µs | **410.1 µs** | 429.9 µs |
| [`adpcm`](adpcm/) | 174.1 µs | 216.5 µs | **146.4 µs** |
| [`echo_cancel`](echo_cancel/) | 145.7 µs | 151.9 µs | **135.6 µs** |
| [`compressor`](compressor/) | 185.8 µs | 135.3 µs | **91.5 µs** |
| [`reverb`](reverb/) | 101.8 µs | 105.9 µs | **58.1 µs** |
| [`traffic_ring`](traffic_ring/) | 74.4 µs | 113.8 µs | **48.6 µs** |
| [`sandpile`](sandpile/) | 150.8 µs | 199.0 µs | **86.5 µs** |
| [`forest_fire`](forest_fire/) | 545.2 µs | 532.5 µs | **505.0 µs** |
| [`epidemic`](epidemic/) | 105.9 µs | 155.2 µs | **100.5 µs** |
| [`diffusion_walk`](diffusion_walk/) | 1,241.2 µs | 1,884.0 µs | **458.2 µs** |
| [`ising`](ising/) | 1,800.3 µs | 1,774.7 µs | **1,192.5 µs** |
| [`coupled_phases`](coupled_phases/) | 126.5 µs | 132.5 µs | **97.8 µs** |
| [`queue_servers`](queue_servers/) | 361.9 µs | 360.6 µs | **167.8 µs** |
| [`pid_plant`](pid_plant/) | **106.0 µs** | 124.2 µs | 107.7 µs |
| [`string_wave`](string_wave/) | 63.0 µs | 60.7 µs | **54.8 µs** |
| [`kmeans`](kmeans/) | **62.8 µs** | 70.3 µs | 64.4 µs |
| [`k_neighbors`](k_neighbors/) | **62.0 µs** | 87.8 µs | 63.4 µs |
| [`perceptron`](perceptron/) | 79.0 µs | 127.0 µs | **53.9 µs** |
| [`ridge_regression`](ridge_regression/) | 53.1 µs | 62.7 µs | **36.0 µs** |
| [`som`](som/) | 216.1 µs | 209.3 µs | **147.3 µs** |
| [`decision_stump`](decision_stump/) | 313.0 µs | 326.5 µs | **127.1 µs** |
| [`dbscan`](dbscan/) | 113.1 µs | 189.8 µs | **104.2 µs** |
| [`viterbi`](viterbi/) | 111.3 µs | 126.4 µs | **102.3 µs** |
| [`naive_bayes`](naive_bayes/) | 59.0 µs | 96.5 µs | **36.6 µs** |
| [`matrix_factor`](matrix_factor/) | 98.4 µs | 131.9 µs | **76.1 µs** |
| [`sparse_matvec`](sparse_matvec/) | 310.1 µs | 324.9 µs | **176.5 µs** |
| [`conjugate_gradient`](conjugate_gradient/) | 110.2 µs | 121.5 µs | **104.4 µs** |
| [`thomas`](thomas/) | 148.4 µs | 146.9 µs | **95.2 µs** |
| [`householder_qr`](householder_qr/) | 49.0 µs | 50.7 µs | **27.9 µs** |
| [`natural_spline`](natural_spline/) | 39.4 µs | 38.1 µs | **33.2 µs** |
| [`simpson`](simpson/) | 116.2 µs | 118.4 µs | **35.1 µs** |
| [`lorenz_rk4`](lorenz_rk4/) | 163.1 µs | **162.5 µs** | 163.0 µs |
| [`bisect_roots`](bisect_roots/) | 444.3 µs | 459.8 µs | **111.6 µs** |
| [`barycentric`](barycentric/) | 93.1 µs | 95.0 µs | **66.5 µs** |
| [`power_iteration`](power_iteration/) | 81.6 µs | 80.6 µs | **61.4 µs** |
| [`point_in_polygon`](point_in_polygon/) | 115.9 µs | 93.5 µs | **49.8 µs** |
| [`hull`](hull/) | 47.3 µs | 49.6 µs | **45.5 µs** |
| [`segment_intersections`](segment_intersections/) | 492.2 µs | 547.6 µs | **129.4 µs** |
| [`line_clip`](line_clip/) | 363.3 µs | 290.2 µs | **183.2 µs** |
| [`bezier_length`](bezier_length/) | 72.5 µs | 75.5 µs | **69.7 µs** |
| [`closest_pair`](closest_pair/) | **51.1 µs** | 114.4 µs | 53.2 µs |
| [`bresenham`](bresenham/) | 310.5 µs | 357.3 µs | **279.3 µs** |
| [`simplify_path`](simplify_path/) | 121.4 µs | 255.1 µs | **98.2 µs** |
| [`rotated_boxes`](rotated_boxes/) | 160.8 µs | 166.8 µs | **117.9 µs** |
| [`hough_lines`](hough_lines/) | 213.9 µs | 276.9 µs | **196.0 µs** |
