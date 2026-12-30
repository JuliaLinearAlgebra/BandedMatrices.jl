module TestCat

using BandedMatrices, LinearAlgebra, Test, Random, FillArrays, SparseArrays

@testset "vcat" begin
    @testset "banded matrices" begin
        a = BandedMatrix(0 => 1:2)
        @test vcat(a) == a

        b = BandedMatrix(0 => 1:3,-1 => 1:2, -2 => 1:1)
        @test_throws DimensionMismatch vcat(a,b)

        c = BandedMatrix(0 => [1.0, 2.0, 3.0], 1 => [1.0, 2.0], 2 => [1.0])
        @test eltype(vcat(b, c)) == Float64
        @test vcat(b, c) == vcat(Matrix(b), Matrix(c))

        for i in ((1,2), (-3,4), (0,-1))
            a = BandedMatrix(ones(Float64, rand(1:10), 5), i)
            b = BandedMatrix(ones(Int64, rand(1:10), 5), i)
            c = BandedMatrix(ones(Int32, rand(1:10), 5), i)
            d = vcat(a, b, c)
            sd = vcat(sparse(a), sparse(b), sparse(c))
            @test eltype(d) == Float64
            @test d == sd
            @test bandwidths(d) == bandwidths(sd)
        end
    end

    @testset "one element" begin
        n = rand(3:20)
        x,y = OneElement(1, (1,1), (1,n)), OneElement(1, (1,n), (1,n))
        b = BandedMatrix((0 => ones(n-2), 1 => -2ones(n - 2), 2 => ones(n - 2)), (n-2, n))
        @test vcat(x,b,y) == Tridiagonal([ones(n - 2); 0], [1 ; -2ones(n - 2); 1], [0; ones(n - 2)])
    end
end

@testset "hvcat" begin
    A=BandedMatrix(2=>1:5); B=BandedMatrix(-2=>1:5); Z=Zeros(7,7)
    function check(rows, blocks, expected)
        C = hvcat(rows, blocks...)
        D = hvcat(rows, Matrix.(blocks)...)
        @test C isa BandedMatrix
        @test C == D
        @test eltype(C) == eltype(D)
        @test bandwidths(C) == expected
    end
    check((2,2), (A,Z,Z,A), (-2,2))
    check((2,2), (A,Z,Z,B), (2,2))
    check((2,2), (B,Z,Z,A), (2,2))
    check((2,2), (B,Z,Z,B), (2,-2))
    check((2,2), (A,B,B,A),(9,5))
    check((2,), (A,B), (-2,5))
    check((1,1), (A,B), (9,2))
    check((2,2), (BandedMatrix(0=>Float32[1,2]),Zeros{Float32}(2,3),Zeros{Float64}(3,2),BandedMatrix(0=>[7,8,9])), (0,0))
    C=BandedMatrix((0=>1:2,), (2,4))
    D=BandedMatrix((-1=>[1,2],), (3,2))
    check((2,2), (C,Zeros(2,2),Zeros(3,4),D),(0,1))
    E=BandedMatrix{Float64}(undef, (0,2), (1,1))
    F=BandedMatrix(0=>1:2)
    check((2,2), (E,Zeros(0,2),F,F),(0,2))
    # Different block partitions in each row, explicitly requested element type, empty bands.
    F = BandedMatrix(0 => [3,4])
    G = BandedMatrix(0 => [5,6])
    H = BandedMatrix((0 => [9,8],), (2,4))
    check((2,1), (F,G,H), (2,2))
    @test Float32[A Z; Z B] == Float32[Matrix(A) Matrix(Z); Matrix(Z) Matrix(B)]
    @test eltype(Float32[A Z; Z B]) == Float32
    E = BandedMatrix{Float64}(undef, (2,2), (0,-1))
    C = [E Zeros(2,2); Zeros(2,2) E]
    @test C isa BandedMatrix
    @test C == zeros(4,4)
    E = BandedMatrix{Float64}(undef, (2,0), (1,1))
    check((2,2), (E,F,Zeros(2,0),G), (2,0))
    E = BandedMatrix{Float64}(undef, (0,0), (0,0))
    check((1,1), (E,E), bandwidths(Zeros(1)))
    @test_throws DimensionMismatch hvcat((2,1), E,F,G)
    @test_throws DimensionMismatch hvcat((2,1), A,B,A)
    @test_throws DimensionMismatch hvcat((2,), A,BandedMatrix(0=>1:3))
    W = BandedMatrix(ones(2,2), (3,4))
    check((2,2), (W,Zeros(2,2),Zeros(2,2),W), (1,1))
    M = BandedMatrix(0 => ComplexF64[1+im, 2-im])
    N = BandedMatrix(0 => BigFloat[3,4])
    check((2,2), (M,Zeros(2,2),Zeros(2,2),N), (0,0))
end

end
