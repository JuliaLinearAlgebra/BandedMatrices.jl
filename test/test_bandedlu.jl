module TestBandedLU

using BandedMatrices, LinearAlgebra, Test, Random
import BandedMatrices: _BandedMatrix

# set prng to some value that avoids test failure
Random.seed!(0)
struct _foo <: Number end


@testset "Banded A\\b" begin
    @testset "banded" begin
        A = brand(5, 1, 1)
        b = Float64[1, 2, 3, 4, 5]

        # dense storage
        Af = Matrix(A)
        bf = copy(b)

        @test Af\bf ≈ A\b

        # check A\b has not overwritten b, but has made a copy
        @test b == [1, 2, 3, 4, 5]
    end

    @testset "advanced interface" begin
        # banded
        A = brand(5, 1, 1)
        b = rand(5)

        # dense storage
        Af = Matrix(A)
        bf = copy(b)
        L,U,p = lu(A)
        Lf,Uf,pf = lu(Af)
        @test L ≈ Lf # storage format is different
        @test U ≈ Uf
        @test p ≈ pf
        lua = lu(A)
        @test lu(lua) === lua
        @test Factorization{Float64}(lua) === lua
        @test Matrix(Factorization{Float32}(lua)) ≈ convert(Matrix{Float32}, Af)
        @test Matrix(copy(lua)) ≈ Af
        @test issuccess(lua)

        # note lu makes copies; these need revision
        # once the lapack storage is built in to a BandedMatrix
        @test Af\bf ≈ lu(A)\copy(b)
        @test Af\bf ≈ ldiv!(A, copy(b))
        @test Af\bf ≈ ldiv!(lu(A), copy(b))
        @test transpose(Af)\bf ≈ transpose(lu(A))\copy(b)
        @test adjoint(Af)\bf ≈ adjoint(lu(A))\copy(b)
    end

    @testset "conversion of inputs if needed" begin
        # factorisation performs conversion
        Ai = _BandedMatrix(rand(1:10, 3, 5), 5, 1, 1)
        @test eltype(lu(Ai)) == Float64

        # no op
        Af = _BandedMatrix(rand(Float32, 3, 5), 5, 1, 1)
        @test eltype(lu(Af)) == Float32

        # linear systems of integer data imply promotion
        Ai = _BandedMatrix(rand(1:10, 3, 5), 5, 1, 1)
        bi = collect(1:5)
        @test eltype(Ai\bi) == Float64
        # this code                     ≈ julia base
        @test Ai\bi                     ≈ Matrix(Ai)\copy(bi)
        @test lu(Ai)\bi             ≈ Matrix(Ai)\copy(bi)

        # check A\b makes a copy of b
        Ai = _BandedMatrix(rand(1:10, 3, 5), 5, 1, 1)
        bi = collect(1:5)
        Ai\bi
        @test bi == [1, 2, 3, 4, 5]
    end

    @testset "det, logdet and logabsdet" begin
        A = brand(10, 2, 1)
        @testset for B in (A, -A, brand(ComplexF64, 10, 1, 2), brand(Float32, 9, 1, 1),
                           _BandedMatrix(rand(1:10, 3, 5), 5, 1, 1), view(A, 1:5, 1:5), brand(0, 0, 1, 1))
            M = Matrix(B)
            @test det(B) ≈ det(lu(B)) ≈ det(M)
            @test typeof(det(B)) == typeof(det(M))
            @test all(logabsdet(B) .≈ logabsdet(M))
            @test all(logabsdet(lu(B)) .≈ logabsdet(M))
            @test logdet(complex(B)) ≈ logdet(complex(M))
        end
        @test_throws DimensionMismatch det(brand(5, 6, 1, 1))
    end

    @testset "singular" begin
        for T in (Float64, ComplexF64)
            A = BandedMatrix{T}(0 => ones(4), 1 => ones(3), -1 => [1, 0, 1]) # the last two rows are equal
            @test_throws SingularException lu(A)
            @test_throws SingularException A \ ones(4)
            F = lu(A; check = false)
            @test !issuccess(F)
            @test det(A) == det(F) == 0
            @test logabsdet(A) == logabsdet(F) == (-Inf, 0)
        end
    end

    @testset "matrix must be square error" begin
        for (n, m) in zip([7, 5], [5, 7])
            A = brand(m, n, 1, 1)
            b = rand(m)
            @test_throws DimensionMismatch lu(A)\b
            @test_throws DimensionMismatch ldiv!(A, b)
            @test_throws DimensionMismatch ldiv!(lu(A), b)
        end
    end

    @testset "transposed algorithm" begin
        # banded
        A = brand(5, 1, 1)
        b = rand(5)

        # dense storage
        Af = Matrix(A)
        bf = copy(b)

        # note lu makes copies; these need revision
        # once the lapack storage is built in to a BandedMatrix
        @test Af'\bf ≈ ldiv!(transpose(lu(A)),  copy(b))
        @test Af'\bf ≈ ldiv!(lu(A'), copy(b))
    end

    @testset "complex input" begin
        # banded
        A = brand(5, 1, 1) + brand(5, 1, 1)*im
        b = rand(5) + rand(5)*im

        # dense storage
        Af = Matrix(A)
        bf = copy(b)

        # note lu makes copies; these need revision
        # once the lapack storage is built in to a BandedMatrix
        @test Af\bf  ≈ A\copy(b)
        @test Af\bf  ≈ lu(A)\copy(b)
        @test Af'\bf ≈ A'\copy(b)
        @test Af'\bf ≈ lu(A')\copy(b)
        @test Af\bf  ≈ ldiv!(lu(A),  copy(b))
        @test Af'\bf ≈ ldiv!(lu(A'), copy(b))
        @test transpose(Af)\bf ≈ ldiv!(transpose(lu(A)),  copy(b))
        @test adjoint(Af)\bf ≈ ldiv!(lu(A'), copy(b))
        @test adjoint(Af)\bf ≈ ldiv!(lu(A)', copy(b))
    end

    @testset "multiple rhs" begin
        # banded
        A = brand(5, 1, 1)
        b = rand(5, 10)

        # dense storage
        Af = Matrix(A)
        bf = copy(b)

        # note lu makes copies; these need revision
        # once the lapack storage is built in to a BandedMatrix
        @test Af\bf  ≈ A\copy(b)
        @test Af\bf  ≈ lu(A)\copy(b)
        @test Af'\bf ≈ A'\copy(b)
        @test Af'\bf ≈ lu(A')\copy(b)
        @test Af\bf  ≈ ldiv!(lu(A),  copy(b))
        @test Af'\bf ≈ ldiv!(lu(A'), copy(b))
        @test Af'\bf ≈ ldiv!(transpose(lu(A)),  copy(b))
        @test Af'\bf ≈ ldiv!(lu(A'), copy(b))
    end

    @testset "properties of factorisation" begin
        BLU = lu(brand(5, 4, 1, 1))
        @test size(BLU) == (5, 4)
        @test size(BLU, 1) == 5
        @test size(BLU, 2) == 4
        @test size(BLU, 3) == 1
        @test_throws BoundsError size(BLU, -1)
        @test_throws BoundsError size(BLU,  0)
    end

    @testset "element types LAPACK does not take (#121)" begin
        A = BandedMatrix{BigFloat}(brand(5, 5, 1, 2) + 5I)
        b = BigFloat[1:5;]
        @test A \ b ≈ Matrix(A) \ b
        @test_throws ArgumentError lu(A)
        @test_throws ArgumentError lu!(brand(5, 5, 1, 2), Val(false))
    end

    @testset "zero matrix" begin
        for A in (BandedMatrix{Float64}(undef, (0,0), (1,1)),
                  BandedMatrix{Float64}(undef, (0,3), (1,1)),
                  BandedMatrix{Float64}(undef, (0,0), (-1,-2)))
            @test lu(A).factors == zeros(size(A)...)
            @test lu(A) \ zeros(0) == zeros(0)
        end
    end

    @testset "Symmetric and Hermitian (ArrayLayouts.jl#243)" begin
        A = brand(10, 10, 2, 2) + 10I
        b = randn(10)
        for S in (Symmetric(A), Symmetric(A, :L), Hermitian(A), Hermitian(A, :L),
                  Hermitian(BandedMatrix(complex.(A, brand(10, 10, 2, 2)))))
            F = lu(S)
            @test F isa BandedMatrices.BandedLU
            eltype(S) <: Real && @test F.L * F.U ≈ F.P * Matrix(S)
            @test F \ b ≈ Matrix(S) \ b
        end
    end
end

end # module
