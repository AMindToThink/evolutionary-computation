In class when explaining Evolutionary Strategies (ES) with variable covariance sampling, Professor Kriegman made a mistake where he said to calculate the covariance of the best points. I was confused, and pointed out that this would result in a drop in variance each iteration. This is not intended behavior, because the initial condition might be far from the optimum. I generated this script to demonstrate what I meant.

What we were missing is that in ES, we use the previous sample mean estimate when calculating the new covariance. This properly stretches out the distribution in promising directions.

https://blog.otoro.net/2017/10/29/visual-evolution-strategies/ 